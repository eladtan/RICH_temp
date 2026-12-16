#ifndef _GRAVITY_TREE_HPP
#define _GRAVITY_TREE_HPP

#ifdef USE_VCL_VECTORIZATION
    #include <vectorclass.h>
#endif // USE_VCL_VECTORIZATION
#include <vector>
#include "GravityTypes.h"
#include <spatial_ds/OctTree/OctTree.hpp>
#include "misc/universal_error.hpp"
#include "MassedValue.hpp"
#include "VOLT/Host.hpp"

//! \brief The loop the gravity trees are built and cleared with: on the host's threads ("rich.gravity.tree")
inline constexpr auto GravityTreeParallelFor = [](size_t n, const auto &task)
{
    VOLT::HostParallelFor("rich.gravity.tree", n, task, true, VOLT::Sched::Dynamic);
};

template<typename T>
class GravityTree;

template<typename T, typename BB_T>
bool ShouldOpenBox(const T &point, const BoundingBox<BB_T> &boundingBox, const T &centerOfMass, double thetaSquared)
{
    typename T::coord_type width2 = boundingBox.getWidthSquared();
    #ifdef USE_VCL_VECTORIZATION
        Vec4d diff(point[0] - centerOfMass[0], point[1] - centerOfMass[1], point[2] - centerOfMass[2], 0);
        Vec4d squared = diff * diff;
        typename T::coord_type distanceToCM2 = squared[0] + squared[1] + squared[2];
    #else // USE_VCL_VECTORIZATION
        typename T::coord_type distanceToCM2 = ((point[0] - centerOfMass[0]) * (point[0] - centerOfMass[0])) + 
                                            ((point[1] - centerOfMass[1]) * (point[1] - centerOfMass[1])) +
                                            ((point[2] - centerOfMass[2]) * (point[2] - centerOfMass[2]));
    #endif // USE_VCL_VECTORIZATION
    return width2 >= (distanceToCM2 * thetaSquared);
}

template<typename Mass_T, typename T>
T CalculateLeafGravityContribution(const Mass_T &nodeValue, const T &point, bool quadrupole = false)
{
    T gravity;
    if(nodeValue.mass == 0)
    {
        return gravity;
    }
    const T &CM = nodeValue.CM;
    const T &temp = point - CM;
    gravity_result_t length = abs(temp); // abs(temp);
    gravity_result_t length2 = length * length;
    if(length < EPSILON)
    {
        // this leaf is the point itself. Gravity should not be calculated
        return gravity;
    }
    gravity_result_t sizeOfForce = 1 / (length2 * length);
    gravity -= temp * (sizeOfForce * nodeValue.mass); // will create a vector in the direction of `temp`, which is in length 1/|temp|^2
    
    T quadrupoleAddition;
    if(quadrupole)
    {
        typename T::coord_type Qfactor = sizeOfForce / length2;
        const typename T::coord_type *Q = nodeValue.Q.data();
        typename T::coord_type dx = temp[0];
        typename T::coord_type dy = temp[1];
        typename T::coord_type dz = temp[2];
        quadrupoleAddition[0] += Qfactor * (dx * Q[0] + dy * Q[1] + dz * Q[2]);
        quadrupoleAddition[1] += Qfactor * (dx * Q[1] + dy * Q[3] + dz * Q[4]);
        quadrupoleAddition[2] += Qfactor * (dx * Q[2] + dy * Q[4] + dz * Q[5]);
        typename T::coord_type mrr = dx * dx * Q[0] + dy * dy * Q[3] + dz * dz * Q[5] + 2 * dx * dy * Q[1] + 2 * dx * dz * Q[2] + 2 * dy * dz * Q[4];
        Qfactor *= -5 * mrr / (2 * length2);
        quadrupoleAddition[0] += Qfactor * dx;
        quadrupoleAddition[1] += Qfactor * dy;
        quadrupoleAddition[2] += Qfactor * dz;
    }
    gravity += quadrupoleAddition;
    return gravity;
}

template<typename T>
class GravityTree
{
public:
    using Node = typename OctTree<MassedValue<T>>::OctTreeNode;

private:
    // void gravityHelper(const Node *node, const std::vector<T> &points, std::vector<bool> &considerPoints, std::vector<Vector3D> &results) const;

    void calculateMassHelper(Node *node);
    void combineChildren(Node *node);

    OctTree<MassedValue<T>> *octTree;
    double theta, thetaSquared;
    bool quadrupole;

public:
    GravityTree(const T &ll, const T &ur, double theta, bool quadrupole = false): 
            octTree(new OctTree<MassedValue<T>>(MassedValue<T>(ll), MassedValue<T>(ur))),
            theta(theta), thetaSquared(theta * theta),
            quadrupole(quadrupole){};

    ~GravityTree()
    {
        this->octTree->clearParallel(GravityTreeParallelFor);
        delete this->octTree;
    };

    void calculateMasses();

    bool build(const std::vector<MassedPoint<T>> &points);

    inline bool find(const T &point){return this->octTree->find(point);};

    T gravity(const T &point, const direction_t *directions = nullptr) const;

    void addExternalValue(const MassedValue<T> &value);

    void addExternalValues(const std::vector<MassedValue<T>> &values);

    template<typename U>
    MassedValue<T> findMatchingMassedValue(const BoundingBox<U> &boundingBox) const;

    std::vector<std::pair<octnode_id_t, MassedValue<T>>> getOpenNodesData(const T &point) const;

    inline bool getQuadrupole() const{return this->quadrupole;};

    inline const OctTree<MassedValue<T>> *getOctTree() const{return this->octTree;};

    inline double getTheta() const{return this->theta;};

    #ifdef DEBUG_MODE
        void print() const{this->octTree->print();};
    #endif // DEBUG_MODE
};

template<typename T>
bool GravityTree<T>::build(const std::vector<MassedPoint<T>> &points)
{
    // On the host's threads: the same tree as inserting the points one by one
    std::vector<MassedValue<T>> values(points.size());
    VOLT::HostParallelFor("rich.gravity.tree", points.size(), [&](size_t k)
    {
        values[k] = MassedValue<T>(points[k].point, points[k].mass);
    });
    this->octTree->insertParallel(values, GravityTreeParallelFor);
    this->calculateMasses();
    return true;

}

template<typename T>
void GravityTree<T>::addExternalValue(const MassedValue<T> &value)
{
    if(value.mass == 0)
    {
        return;
    }
    MassedValue<T> correctedValue;
    correctedValue.value = value.CM;
    correctedValue.CM = value.CM;
    correctedValue.mass = value.mass;
    for(int i = 0; i < 6; i++)
    {
        correctedValue.Q[i] = value.Q[i];
    }
    if(!this->octTree->insert(correctedValue))
    {
        UniversalError eo("Could not add a point to the gravity tree");
        eo.addEntry("Point", correctedValue);
        throw eo;
    }
}

template<typename T>
void GravityTree<T>::addExternalValues(const std::vector<MassedValue<T>> &values)
{
    for(const MassedValue<T> &value : values)
        this->addExternalValue(value);
}

template<typename T>
template<typename U>
MassedValue<T> GravityTree<T>::findMatchingMassedValue(const BoundingBox<U> &boundingBox) const
{
    const Node *node = this->octTree->findNodeContainingBoundingBox(boundingBox);
    if(node == nullptr)
    {
        UniversalError eo("GravityTree::findMatchingMassedValue: node containing bounding box could not be found");
        eo.addEntry("Bounding Box", boundingBox);
        throw eo;
    }
    return node->value;
}

template<typename T>
std::vector<std::pair<octnode_id_t, MassedValue<T>>> GravityTree<T>::getOpenNodesData(const T &point) const
{
    std::vector<std::pair<octnode_id_t, MassedValue<T>>> values;
    const Node *startingNode = this->octTree->getRoot();
    std::vector<std::pair<const Node*, bool>> stack; // per call: walks run on several threads
    stack.push_back({startingNode, startingNode->boundingBox.contains(point)});

    while(!stack.empty())
    {
        const Node *node = stack[stack.size() - 1].first;
        bool containsPoint = stack[stack.size() - 1].second;
        stack.pop_back();

        if(node == nullptr)
        {
            continue;
        }
        
        // always push the child that contains the node
        if(!node->isLeaf and (containsPoint or ShouldOpenBox(point, node->boundingBox, node->value.CM, this->thetaSquared)))
        {
            int childContains = -1;
            // open the box
            if(containsPoint)
            {
                childContains = node->getChildNumberContaining(point); // child index that contains that node
                stack.push_back({node->children[childContains], true});
            }
            for(int i = 0; i < CHILDREN; i++)
            {
                if(i == childContains)
                {
                    continue;
                }
                stack.push_back({node->children[i], false});
            }
        }
        else
        {
            values.push_back({node->id, node->value});
        }
    }
    return values;
}

template<typename T>
void GravityTree<T>::calculateMasses()
{
    // The subtrees below depth 2 on the host's threads, then the nodes above them, children before parents
    Node *root = this->octTree->getRoot();
    std::vector<Node*> upper; // depths 0 and 1, parents first
    std::vector<Node*> subtrees; // depth 2
    if(root != nullptr)
    {
        upper.push_back(root);
    }
    for(size_t k = 0; k < upper.size(); ++k)
    {
        Node *node = upper[k];
        for(Node *child : node->children)
        {
            if(child != nullptr)
            {
                (node == root ? upper : subtrees).push_back(child);
            }
        }
    }
    GravityTreeParallelFor(subtrees.size(), [&](size_t k) { this->calculateMassHelper(subtrees[k]); });
    for(auto node = upper.rbegin(); node != upper.rend(); ++node)
    {
        this->combineChildren(*node);
    }
}

template<typename T>
void GravityTree<T>::calculateMassHelper(Node *node)
{
    if(node == nullptr)
    {
        return;
    }
    for(Node *child : node->children)
    {
        this->calculateMassHelper(child);
    }
    this->combineChildren(node);
}

//! \brief An internal node's mass, center of mass and quadrupole, from its children's (a leaf keeps its own)
template<typename T>
void GravityTree<T>::combineChildren(Node *node)
{
    MassedValue<T> &value = node->value;
    std::array<typename MassedValue<T>::coord_type, 6> &Q = value.Q;

    if(!node->isLeaf)
    {
        // internal node
        // the mass should be the accumulative mass. Calculate also the center of mass
        value.mass = 0;
        value.CM = T();
        for(int i = 0; i < CHILDREN; i++)
        {
            Node *child = node->children[i];
            if(child != nullptr)
            {
                const MassedValue<T> &childValue = child->value;
                value.CM += (childValue.CM) * (childValue.mass);
                value.mass += childValue.mass;
            }
        }
        if(value.mass != 0)
        {
            value.CM = value.CM / value.mass;
        }
        else
        {
            value.CM = (node->boundingBox.getLL() + node->boundingBox.getUR()) *
                       static_cast<typename T::coord_type>(0.5);
        }

        // reset Q
        for(int i = 0; i < 6; i++)
        {
            Q[i] = 0;
        }

        // calculate Q
        if(this->quadrupole && value.mass != 0)
        {
            for(int i = 0; i < CHILDREN; i++)
            {
                const Node *child = node->children[i];
                if(child != nullptr)
                {
                    const MassedValue<T> &childValue = child->value;
                    const gravity_result_t &childMass = childValue.mass;
                    double qx = childValue.CM[0] - value.CM[0];
                    double qy = childValue.CM[1] - value.CM[1];
                    double qz = childValue.CM[2] - value.CM[2];
                    double qr2 = (qx * qx) + (qy * qy) + (qz * qz);
                    Q[0] += childValue.Q[0] + childMass * (3 * (qx * qx) - qr2);
                    Q[1] += childValue.Q[1] + (3 * childMass) * (qx * qy);
                    Q[2] += childValue.Q[2] + (3 * childMass) * (qx * qz);
                    Q[3] += childValue.Q[3] + childMass * (3 * (qy * qy) - qr2);
                    Q[4] += childValue.Q[4] + (3 * childMass) * (qz * qy);
                }
            }
            Q[5] = -Q[0] - Q[3];
        }
    }
}

template<typename T>
T GravityTree<T>::gravity(const T &point, const direction_t *directions) const
{
    T gravity;
    const Node *startingNode = this->octTree->getNodeByDirections(directions);
    std::vector<std::pair<const Node*, bool>> stack; // per call: walks run on several threads
    stack.reserve(this->octTree->getDepth() * CHILDREN);
    stack.push_back({startingNode, startingNode->boundingBox.contains(point)});
    
    while(!stack.empty())
    {
        const Node *node = stack.back().first;
        bool containsPoint = stack.back().second;
        stack.pop_back();

        if(node == nullptr)
        {
            continue;
        }

        // always push the child that contains the node
        if(!node->isLeaf and (containsPoint or ShouldOpenBox(point, node->boundingBox, node->value.CM, this->thetaSquared)))
        {
            int childContains = -1;
            // open the box
            if(containsPoint)
            {
                childContains = node->getChildNumberContaining(point); // child index that contains that node
                stack.push_back({node->children[childContains], true});
            }
            for(int i = 0; i < CHILDREN; i++)
            {
                if(i == childContains)
                {
                    continue;
                }
                stack.push_back({node->children[i], false});
            }
        }
        else
        {
            // do not open the box
            // activate quadrupole only for non-value nodes
            gravity += CalculateLeafGravityContribution(node->value, point, this->quadrupole);
        }
    }
    return gravity;
}

#endif // _GRAVITY_TREE_HPP
