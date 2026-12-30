// What Windows programs need of the environment to find the system and the
// user's folders, besides what the Mac's need (systemEnv in sys_windows.go).
const names = ['SystemRoot', 'windir', 'SystemDrive', 'ComSpec', 'PATHEXT', 'TEMP', 'TMP', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'ProgramData', 'ProgramFiles', 'ProgramFiles(x86)', 'USERNAME', 'NUMBER_OF_PROCESSORS', 'PROCESSOR_ARCHITECTURE', 'OS'];

// systemEnv is that part of this process's environment, empty elsewhere.
export function systemEnv() {
    if (process.platform !== 'win32') {
        return {};
    }
    return Object.fromEntries(names.filter((name) => process.env[name] !== undefined).map((name) => [name, process.env[name]]));
}
