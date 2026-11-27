/* Copyright 2026 PIConGPU contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include "../../tests/RestartPrecision/checks.hpp"

#include <catch2/catch_test_macros.hpp>

TEST_CASE("Restart widens FP32 chunks after completing the deferred read", "[openPMD][restart]")
{
    REQUIRE_NOTHROW(restartPrecisionTest::widening());
}

TEST_CASE("Restart preserves native datatypes", "[openPMD][restart]")
{
    REQUIRE_NOTHROW(restartPrecisionTest::nativeTypes());
}

TEST_CASE("Restart preserves empty-rank flushes and propagates read errors", "[openPMD][restart]")
{
    REQUIRE_NOTHROW(restartPrecisionTest::emptyAndFailures());
}

TEST_CASE("Restart converts particle components and field subdomains", "[openPMD][restart]")
{
    REQUIRE_NOTHROW(restartPrecisionTest::layouts());
}
