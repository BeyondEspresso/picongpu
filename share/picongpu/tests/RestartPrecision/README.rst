Restart precision validation
============================

These checks exercise the production openPMD restart chunk reader's automatic FP32-to-FP64 widening.
The dependency-free checks use a strict, deferred record reader and are also registered in PIConGPU's existing Catch2 unit suite.
They cover exact widening (including the momentum boundaries 4096, 8192 and 16384), signed zero, subnormal values, infinities, NaNs, native FP32/FP64 reads, integer IDs above 2**53, empty chunks, flush failures, buffer lifetime, particle component scattering and field subdomains.
They check that ordinary mismatched reads do not acquire implicit narrowing or integer-to-floating-point conversions.

Run locally without MPI, a GPU or openPMD API, from the repository root:

.. code-block:: bash

   cmake -S share/picongpu/tests/RestartPrecision -B /tmp/restart-precision
   cmake --build /tmp/restart-precision
   ctest --test-dir /tmp/restart-precision --output-on-failure

With an installed openPMD API C++ package, enable an additional file round-trip test:

.. code-block:: bash

   cmake -S share/picongpu/tests/RestartPrecision -B /tmp/restart-precision-io \
       -DRESTART_PRECISION_WITH_OPENPMD=ON \
       -DopenPMD_DIR=/path/to/lib/cmake/openPMD
   cmake --build /tmp/restart-precision-io
   ctest --test-dir /tmp/restart-precision-io --output-on-failure

The default backend extension is ``json``.
Set ``-DRESTART_PRECISION_EXTENSION=h5`` or ``bp5`` to exercise another backend enabled in that openPMD API installation.
The test creates small synthetic datasets in the build directory, reads FP32 particles, fields and PML-shaped records into FP64, writes FP64 output, and reads it back.
It also checks constant records, native datatypes, particle offsets, field hyperslabs and rejection of ordinary FP64-to-FP32 reads.
The generated files are test fixtures, not complete PIConGPU checkpoints.

These tests do not exercise a full simulation restart, MPI collectives or device upload.
Before production use, perform a small FP32 checkpoint / FP64 restart with the intended backend and build configuration, including empty ranks and PML if applicable.
Check particle counts and IDs, restored fields and momenta, and the datatype of a subsequent checkpoint.
