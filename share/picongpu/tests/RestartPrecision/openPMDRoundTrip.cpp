/* Copyright 2026 PIConGPU contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include <openPMD/openPMD.hpp>
#include <picongpu/plugins/openPMD/restart/LoadChunk.hpp>

namespace
{
    void check(bool condition, char const* message)
    {
        if(!condition)
            throw std::runtime_error(message);
    }

    template<typename T, typename T_Record>
    void store(T_Record record, std::vector<T> const& values, openPMD::Extent const& extent)
    {
        record.resetDataset(openPMD::Dataset(openPMD::determineDatatype<T>(), extent));
        if(!values.empty())
        {
            auto buffer = std::shared_ptr<T>(new T[values.size()], std::default_delete<T[]>{});
            std::copy(values.begin(), values.end(), buffer.get());
            record.storeChunk(buffer, openPMD::Offset(extent.size(), 0), extent);
        }
    }

    template<typename T, typename T_Record>
    std::vector<T> load(T_Record record, openPMD::Offset offset, openPMD::Extent extent)
    {
        uint64_t size = 1;
        for(auto const dimension : extent)
            size *= dimension;
        std::vector<T> result(size);
        picongpu::openPMD::restart::loadChunk<T>(
            record,
            offset,
            extent,
            [&]() { record.seriesFlush(); },
            [&](auto const& buffer)
            {
                for(uint64_t i = 0; i < size; ++i)
                    result[i] = static_cast<T>(buffer.get()[i]);
            });
        return result;
    }
} // namespace

int main(int argc, char** argv)
{
    try
    {
        check(argc == 2, "Expected the output file path");
        std::filesystem::path const inputPath(argv[1]);
        auto const outputPath
            = inputPath.parent_path() / (inputPath.stem().string() + "-fp64" + inputPath.extension().string());
        std::vector<float> const momentum{0.1f, 4096.f, 16384.f};
        std::vector<float> const mesh{0.f, 1.f, 2.f, 3.f, 4.f, 5.f};
        std::vector<double> const precise{1. + 0x1p-40, 16384.0005, 1.e100};
        std::vector<uint64_t> const ids{(uint64_t{1} << 53) + 1, (uint64_t{1} << 63) + 7, 42};
        auto const scalar = openPMD::RecordComponent::SCALAR;
        {
            openPMD::Series series(inputPath.string(), openPMD::Access::CREATE);
            auto iteration = series.iterations[0];
            store(iteration.particles["e"]["momentum"]["y"], momentum, {3});
            store(iteration.particles["e"]["id"][scalar], ids, {3});
            store(iteration.particles["e"]["alreadyDouble"][scalar], precise, {3});
            auto weighting = iteration.particles["e"]["weighting"][scalar];
            weighting.resetDataset(openPMD::Dataset(openPMD::Datatype::FLOAT, {3}));
            weighting.makeConstant(1.5f);
            store(iteration.meshes["E"]["x"], mesh, {2, 3});
            store(iteration.meshes["pml_E_xneg"]["xy"], mesh, {2, 3});
            series.flush();
        }
        {
            openPMD::Series input(inputPath.string(), openPMD::Access::READ_ONLY);
            openPMD::Series output(outputPath.string(), openPMD::Access::CREATE);
            auto source = input.iterations[0];
            auto destination = output.iterations[0];
            auto p = load<double>(source.particles["e"]["momentum"]["y"], {0}, {3});
            for(size_t i = 0; i < p.size(); ++i)
                check(p[i] == double(momentum[i]), "Particle widening");
            auto chunk = load<double>(source.particles["e"]["momentum"]["y"], {1}, {2});
            check(chunk == std::vector<double>{4096., 16384.}, "Particle chunk offset");
            auto empty = load<double>(source.particles["e"]["momentum"]["y"], {3}, {0});
            check(empty.empty(), "Empty rank reading an existing record");
            check(load<float>(source.particles["e"]["momentum"]["y"], {0}, {3}) == momentum, "Native FP32");
            check(load<double>(source.particles["e"]["alreadyDouble"][scalar], {0}, {3}) == precise, "Native FP64");
            auto storedIds = load<uint64_t>(source.particles["e"]["id"][scalar], {0}, {3});
            check(storedIds == ids, "Exact integer IDs");
            auto weights = load<double>(source.particles["e"]["weighting"][scalar], {0}, {3});
            check(weights == std::vector<double>{1.5, 1.5, 1.5}, "Constant record widening");
            auto field = load<double>(source.meshes["E"]["x"], {0, 1}, {2, 2});
            check(field == std::vector<double>{1., 2., 4., 5.}, "Field hyperslab widening");
            check(load<double>(source.meshes["pml_E_xneg"]["xy"], {0, 1}, {2, 2}) == field, "PML hyperslab widening");
            bool rejected = false;
            try
            {
                load<float>(source.particles["e"]["alreadyDouble"][scalar], {0}, {3});
            }
            catch(std::runtime_error const&)
            {
                rejected = true;
            }
            check(rejected, "Ordinary FP64 data must not be silently narrowed");
            store(destination.particles["e"]["momentum"]["y"], p, {3});
            store(destination.particles["e"]["id"][scalar], storedIds, {3});
            store(destination.particles["e"]["weighting"][scalar], weights, {3});
            store(destination.meshes["E"]["x"], field, {2, 2});
            output.flush();
        }
        {
            openPMD::Series series(outputPath.string(), openPMD::Access::READ_ONLY);
            auto iteration = series.iterations[0];
            auto record = iteration.particles["e"]["momentum"]["y"];
            check(record.getDatatype() == openPMD::Datatype::DOUBLE, "Restart output datatype");
            auto p = load<double>(record, {0}, {3});
            for(size_t i = 0; i < p.size(); ++i)
                check(p[i] == double(momentum[i]), "Second FP64 read preserves widened values");
            check(load<uint64_t>(iteration.particles["e"]["id"][scalar], {0}, {3}) == ids, "Second ID read");
            check(
                load<double>(iteration.meshes["E"]["x"], {0, 0}, {2, 2}) == std::vector<double>{1., 2., 4., 5.},
                "Second field read");
        }
        std::cout << "openPMD restart precision round trip passed\n";
    }
    catch(std::exception const& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
