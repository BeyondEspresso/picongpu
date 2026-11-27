/* Copyright 2026 PIConGPU contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 */

#pragma once

#include <algorithm>
#include <memory>
#include <type_traits>

namespace picongpu::openPMD::restart
{
    /** Read a checkpoint chunk and consume it after completing the deferred read.
     *
     * openPMD requires the buffer type to match the stored dataset type. For a double destination,
     * a float dataset is therefore read into a float buffer; the consumer widens values while copying
     * them into the destination. All other requests retain openPMD's usual datatype checks.
     *
     * The record, offset and extent follow the openPMD RecordComponent interface. The consumer receives
     * a shared_ptr to the stored component type, which can differ from T_Destination only for float -> double.
     * An empty local extent skips the read but still invokes flush and consume, preserving collective flushes.
     * The caller must synchronize outstanding simulation tasks before calling this function.
     *
     * @tparam T_Destination component type of the destination array
     * @param flush completes the pending read using the caller's existing flush scope
     * @param consume copies the loaded values; called synchronously, after flush
     */
    template<
        typename T_Destination,
        typename T_RecordComponent,
        typename T_Offset,
        typename T_Extent,
        typename T_Flush,
        typename T_Consume>
    void loadChunk(
        T_RecordComponent& record,
        T_Offset const& offset,
        T_Extent const& extent,
        T_Flush const& flush,
        T_Consume const& consume)
    {
        auto const read = [&]<typename T_Stored>()
        {
            std::shared_ptr<T_Stored> buffer;
            if(std::none_of(extent.begin(), extent.end(), [](auto const size) { return size == 0; }))
                buffer = record.template loadChunk<T_Stored>(offset, extent);
            flush();
            consume(buffer);
        };

        if constexpr(std::is_same_v<T_Destination, double>)
        {
            using Datatype = std::decay_t<decltype(record.getDatatype())>;
            if(record.getDatatype() == Datatype::FLOAT)
            {
                read.template operator()<float>();
                return;
            }
        }
        read.template operator()<T_Destination>();
    }
} // namespace picongpu::openPMD::restart
