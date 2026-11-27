/* Copyright 2026 PIConGPU contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "checks.hpp"

#include <iostream>

int main()
{
    try
    {
        restartPrecisionTest::widening();
        restartPrecisionTest::nativeTypes();
        restartPrecisionTest::emptyAndFailures();
        restartPrecisionTest::layouts();
        std::cout << "Restart precision checks passed\n";
    }
    catch(std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
