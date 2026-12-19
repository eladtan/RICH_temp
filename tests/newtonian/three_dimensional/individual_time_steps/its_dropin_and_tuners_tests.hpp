#ifndef ITS_DROPIN_AND_TUNERS_TESTS_HPP
#define ITS_DROPIN_AND_TUNERS_TESTS_HPP

struct ItsDropInAndTunersSummary
{
    int dropin_api_passed = 0;
    int checkpoint_restart_passed = 0;
    int auto_tuners_passed = 0;
    int two_ply_wake_conservation_passed = 0;
    int struct_fpe_passed = 0;
};

void runItsDropInAndTunersTests(ItsDropInAndTunersSummary& summary);

#endif // ITS_DROPIN_AND_TUNERS_TESTS_HPP
