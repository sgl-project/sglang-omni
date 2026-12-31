// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace omni_common {

// On Windows, flushes the standard streams and ends the process at once with
// exit_code; elsewhere returns exit_code for the caller to exit with.
int EndProcess(int exit_code);

} // namespace omni_common
