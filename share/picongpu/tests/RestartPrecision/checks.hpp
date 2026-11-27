/* Copyright 2026 PIConGPU contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <picongpu/plugins/openPMD/restart/LoadChunk.hpp>

namespace restartPrecisionTest
{
    inline void check(bool condition, char const* message)
    {
        if(!condition)
            throw std::runtime_error(message);
    }

    enum class Datatype
    {
        FLOAT,
        DOUBLE,
        UINT64,
        CHAR
    };

    /** A strict, deferred record reader. No buffer is populated until flush().
     * It deliberately rejects mismatched loadChunk types like openPMD's ordinary datasets.
     */
    template<typename T_Stored>
    struct Record
    {
        std::vector<T_Stored> values;
        std::vector<uint64_t> shape;
        unsigned reads = 0;
        unsigned flushes = 0;
        std::function<void()> pending{};

        Datatype getDatatype() const
        {
            if constexpr(std::is_same_v<T_Stored, float>)
                return Datatype::FLOAT;
            else if constexpr(std::is_same_v<T_Stored, double>)
                return Datatype::DOUBLE;
            else if constexpr(std::is_same_v<T_Stored, uint64_t>)
                return Datatype::UINT64;
            else
                return Datatype::CHAR;
        }

        template<typename T_Read>
        std::shared_ptr<T_Read> loadChunk(std::vector<uint64_t> offset, std::vector<uint64_t> extent)
        {
            if constexpr(!std::is_same_v<T_Read, T_Stored>)
                throw std::runtime_error("datatype mismatch");
            else
            {
                check(!pending, "Previous read must be flushed");
                check(offset.size() == shape.size() && extent.size() == shape.size(), "Chunk dimensions");
                uint64_t count = 1;
                for(size_t d = 0; d < shape.size(); ++d)
                {
                    check(offset[d] + extent[d] <= shape[d], "Chunk bounds");
                    count *= extent[d];
                }
                check(count > 0, "Empty local chunks must not schedule a read");
                ++reads;
                auto buffer = std::shared_ptr<T_Read>(new T_Read[count], std::default_delete<T_Read[]>{});
                pending = [this, weak = std::weak_ptr<T_Read>(buffer), offset, extent, count]()
                {
                    auto data = weak.lock();
                    check(bool(data), "Read buffer must live through the flush");
                    for(uint64_t i = 0; i < count; ++i)
                    {
                        uint64_t remaining = i;
                        uint64_t source = 0;
                        uint64_t stride = 1;
                        for(size_t reverse = shape.size(); reverse > 0; --reverse)
                        {
                            auto const d = reverse - 1;
                            source += (offset[d] + remaining % extent[d]) * stride;
                            remaining /= extent[d];
                            stride *= shape[d];
                        }
                        data.get()[i] = values.at(source);
                    }
                };
                return buffer;
            }
        }

        void flush()
        {
            ++flushes;
            if(pending)
            {
                pending();
                pending = {};
            }
        }
    };

    template<typename T_Destination, typename T_Stored>
    std::vector<T_Destination> read(Record<T_Stored>& record, uint64_t offset, uint64_t count)
    {
        std::vector<T_Destination> result(count);
        auto const previousFlushes = record.flushes;
        picongpu::openPMD::restart::loadChunk<T_Destination>(
            record,
            std::vector<uint64_t>{offset},
            std::vector<uint64_t>{count},
            [&]() { record.flush(); },
            [&](auto const& buffer)
            {
                check(record.flushes == previousFlushes + 1 && !record.pending, "Consume only after one flush");
                if(count == 0)
                    check(!buffer, "No allocation for empty chunk");
                for(uint64_t i = 0; i < count; ++i)
                    result[i] = static_cast<T_Destination>(buffer.get()[i]);
            });
        return result;
    }

    inline void widening()
    {
        Record<float> record{
            {0.f,
             -0.f,
             0.1f,
             -3.25f,
             4096.f,
             8192.f,
             16384.f,
             std::numeric_limits<float>::denorm_min(),
             std::numeric_limits<float>::max(),
             std::numeric_limits<float>::infinity(),
             std::numeric_limits<float>::quiet_NaN()},
            {11}};
        auto result = read<double>(record, 0, 11);
        for(size_t i = 0; i < 10; ++i)
        {
            check(result[i] == double(record.values[i]), "Exact FP32 to FP64 widening");
            check(std::signbit(result[i]) == std::signbit(record.values[i]), "Preserve sign including negative zero");
        }
        check(std::isnan(result.back()), "Preserve NaN classification");
        check(record.reads == 1 && record.flushes == 1, "Single read and flush");
        auto chunk = read<double>(record, 4, 3);
        check(chunk == std::vector<double>{4096., 8192., 16384.}, "Nonzero particle offset");
    }

    inline void nativeTypes()
    {
        Record<float> single{{0.1f, 16384.f}, {2}};
        check(read<float>(single, 0, 2) == single.values, "Native FP32");
        Record<double> wide{{1. + std::ldexp(1., -40), 1.e100}, {2}};
        check(read<double>(wide, 0, 2) == wide.values, "Native FP64 must not narrow through FP32");
        Record<uint64_t> ids{{(uint64_t{1} << 53) + 1, std::numeric_limits<uint64_t>::max()}, {2}};
        check(read<uint64_t>(ids, 0, 2) == ids.values, "Integer IDs must not pass through floating point");
        Record<char> bytes{{char(0), char(127), char(-1)}, {3}};
        check(read<char>(bytes, 0, 3) == bytes.values, "Native byte values");
    }

    inline void emptyAndFailures()
    {
        Record<float> empty{{}, {0}};
        check(read<double>(empty, 0, 0).empty(), "Empty rank");
        check(empty.reads == 0 && empty.flushes == 1, "Empty ranks still participate in flush");
        picongpu::openPMD::restart::loadChunk<double>(
            empty,
            std::vector<uint64_t>{0, 0},
            std::vector<uint64_t>{3, 0},
            [&]() { empty.flush(); },
            [&](auto const& buffer) { check(!buffer, "Empty multidimensional chunk"); });
        check(empty.reads == 0 && empty.flushes == 2, "One flush for each empty component");

        Record<double> wrong{{1.}, {1}};
        bool rejected = false;
        try
        {
            read<float>(wrong, 0, 1);
        }
        catch(std::runtime_error const&)
        {
            rejected = true;
        }
        check(rejected && wrong.flushes == 0, "Do not introduce FP64 to FP32 narrowing");
        Record<uint64_t> ids{{7}, {1}};
        rejected = false;
        try
        {
            read<double>(ids, 0, 1);
        }
        catch(std::runtime_error const&)
        {
            rejected = true;
        }
        check(rejected, "Do not introduce integer to floating-point conversion");

        Record<float> failed{{1.f}, {1}};
        bool consumed = false;
        rejected = false;
        try
        {
            picongpu::openPMD::restart::loadChunk<double>(
                failed,
                std::vector<uint64_t>{0},
                std::vector<uint64_t>{1},
                []() { throw std::runtime_error("I/O failed"); },
                [&](auto const&) { consumed = true; });
        }
        catch(std::runtime_error const&)
        {
            rejected = true;
        }
        check(rejected && !consumed, "Propagate failed flush without consuming uninitialized data");
    }

    inline void layouts()
    {
        // Scalar records are scattered into interleaved particle components.
        std::array<std::array<double, 3>, 2> particles{};
        for(unsigned component = 0; component < 3; ++component)
        {
            Record<float> record{{-99.f, float(component) + 0.25f, float(component) + 10.25f}, {3}};
            picongpu::openPMD::restart::loadChunk<double>(
                record,
                std::vector<uint64_t>{1},
                std::vector<uint64_t>{2},
                [&]() { record.flush(); },
                [&](auto const& buffer)
                {
                    for(unsigned i = 0; i < 2; ++i)
                        particles[i][component] = static_cast<double>(buffer.get()[i]);
                });
        }
        check(particles[0] == std::array<double, 3>{0.25, 1.25, 2.25}, "First interleaved particle");
        check(particles[1] == std::array<double, 3>{10.25, 11.25, 12.25}, "Second interleaved particle");

        Record<float> mesh{{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {3, 4}};
        std::array<double, 16> guarded;
        guarded.fill(-1.);
        picongpu::openPMD::restart::loadChunk<double>(
            mesh,
            std::vector<uint64_t>{1, 1},
            std::vector<uint64_t>{2, 2},
            [&]() { mesh.flush(); },
            [&](auto const& buffer)
            {
                for(unsigned i = 0; i < 4; ++i)
                    guarded[(1 + i / 2) * 4 + 1 + i % 2] = static_cast<double>(buffer.get()[i]);
            });
        check(guarded[5] == 5. && guarded[6] == 6. && guarded[9] == 9. && guarded[10] == 10., "Field subdomain");
        check(guarded[0] == -1. && guarded[15] == -1., "Guard values unchanged by chunk copy");
    }
} // namespace restartPrecisionTest
