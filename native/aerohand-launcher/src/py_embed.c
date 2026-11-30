#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <unistd.h>

int aerohand_run_python_app(
    const char *repo_root,
    const char *venv_python,
    const char *py_home,
    const char *module_name
) {
    if (repo_root && repo_root[0] != '\0') {
        if (chdir(repo_root) != 0) {
            return 2;
        }
    }
    setenv("AEROHAND_BUNDLE_LAUNCH", "1", 1);

    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;

    status = PyConfig_SetBytesString(&config, &config.executable, venv_python);
    if (PyStatus_Exception(status)) goto fail;

    status = PyConfig_SetBytesString(&config, &config.home, py_home);
    if (PyStatus_Exception(status)) goto fail;

    status = PyConfig_SetBytesString(&config, &config.run_module, module_name);
    if (PyStatus_Exception(status)) goto fail;

    status = Py_InitializeFromConfig(&config);
    if (PyStatus_Exception(status)) goto fail;
    PyConfig_Clear(&config);

    return Py_RunMain();

fail:
    PyConfig_Clear(&config);
    if (PyStatus_IsExit(status)) {
        return status.exitcode;
    }
    Py_ExitStatusException(status);
    return 1;
}
