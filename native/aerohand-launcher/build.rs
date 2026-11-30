use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/py_embed.c");
    println!("cargo:rerun-if-env-changed=AEROHAND_REPO_ROOT");
    println!("cargo:rerun-if-env-changed=AEROHAND_VENV_PYTHON");
    println!("cargo:rerun-if-env-changed=AEROHAND_PYTHON_HOME");
    println!("cargo:rerun-if-env-changed=AEROHAND_PYTHON_INCLUDE");
    println!("cargo:rerun-if-env-changed=AEROHAND_PYTHON_LIBDIR");
    println!("cargo:rerun-if-env-changed=AEROHAND_PYTHON_VER");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let default_repo = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.clone());

    let repo_root = env::var("AEROHAND_REPO_ROOT")
        .unwrap_or_else(|_| default_repo.to_string_lossy().into_owned());
    let venv_python = env::var("AEROHAND_VENV_PYTHON")
        .unwrap_or_else(|_| format!("{}/.venv/bin/python", repo_root));

    println!("cargo:rustc-env=AEROHAND_BUILD_REPO_ROOT={}", repo_root);
    println!("cargo:rustc-env=AEROHAND_BUILD_VENV_PYTHON={}", venv_python);

    if env::var_os("CARGO_FEATURE_EMBED_PYTHON").is_none() {
        println!("cargo:rustc-env=AEROHAND_BUILD_PYTHON_HOME=");
        return;
    }

    let py_home = env::var("AEROHAND_PYTHON_HOME")
        .expect("AEROHAND_PYTHON_HOME must be set when building with --features embed-python");
    let py_include = env::var("AEROHAND_PYTHON_INCLUDE")
        .expect("AEROHAND_PYTHON_INCLUDE must be set when building with --features embed-python");
    let py_libdir = env::var("AEROHAND_PYTHON_LIBDIR")
        .expect("AEROHAND_PYTHON_LIBDIR must be set when building with --features embed-python");
    let py_ver = env::var("AEROHAND_PYTHON_VER")
        .expect("AEROHAND_PYTHON_VER must be set when building with --features embed-python");

    println!("cargo:rustc-env=AEROHAND_BUILD_PYTHON_HOME={}", py_home);

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("py_embed.o");
    let lib_path = out_dir.join("libpy_embed.a");

    let status = Command::new("clang")
        .args([
            "-O2",
            "-c",
            "src/py_embed.c",
            "-I",
            &py_include,
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to execute clang for py_embed.c");
    assert!(status.success(), "clang failed compiling src/py_embed.c");

    let ar_status = Command::new("ar")
        .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("failed to execute ar for libpy_embed.a");
    assert!(ar_status.success(), "ar failed archiving libpy_embed.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=py_embed");
    println!("cargo:rustc-link-search=native={}", py_libdir);
    println!("cargo:rustc-link-lib=dylib=python{}", py_ver);
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", py_libdir);
}
