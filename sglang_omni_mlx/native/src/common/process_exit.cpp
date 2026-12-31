// SPDX-License-Identifier: Apache-2.0
#include "common/process_exit.h"

#include <cstdio>
#include <iostream>

#ifdef _WIN32
#include <windows.h>
#endif

namespace omni_common {

int EndProcess(int exit_code) {
#ifdef _WIN32
  std::cout.flush();
  std::cerr.flush();
  std::fflush(nullptr);
  // Note (Bojing Yu): exit and _Exit end the other threads and then run the
  // DLLs' detach code; there the CUDA runtime's teardown of a context that
  // MLX used spins forever in the driver (an unkillable process) or replaces
  // the exit code with 2170. TerminateProcess skips that teardown.
  TerminateProcess(GetCurrentProcess(), static_cast<UINT>(exit_code));
#endif
  return exit_code;
}

} // namespace omni_common
