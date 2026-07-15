use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let cuda_path = find_cuda_path().unwrap_or_else(|| {
        panic!(
            "feature \"cuda\" enabled but CUDA Toolkit not found. \
             Set CUDA_PATH (e.g. C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v12.x) \
             or install the toolkit and ensure nvcc is on PATH."
        )
    });

    let nvcc = nvcc_path(&cuda_path);
    if !nvcc.exists() {
        panic!("nvcc not found at {}", nvcc.display());
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let include_dir = manifest_dir.join("cuda").join("include");
    let src_dir = manifest_dir.join("cuda").join("src");

    let sources = [
        src_dir.join("cut_serial.cu"),
        src_dir.join("cut_parallel.cu"),
        src_dir.join("api.cu"),
    ];

    for src in &sources {
        println!("cargo:rerun-if-changed={}", src.display());
    }
    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("fastcdc.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("gear_tables.h").display()
    );

    let lib_name = "fastcdc_cuda_native";
    let obj_ext = if cfg!(target_os = "windows") {
        "obj"
    } else {
        "o"
    };

    // On Windows nvcc needs MSVC (cl.exe). Prefer PATH, else vswhere + -ccbin.
    let ccbin = find_msvc_cl();
    if cfg!(target_os = "windows") && ccbin.is_none() {
        panic!(
            "nvcc needs MSVC cl.exe. Install Visual Studio Build Tools \
             (Desktop development with C++) or run from \"x64 Native Tools Command Prompt\"."
        );
    }

    let mut objects = Vec::new();
    for src in &sources {
        let stem = src.file_stem().unwrap().to_string_lossy();
        let obj = out_dir.join(format!("{stem}.{obj_ext}"));
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-c", "-O3", "-std=c++17"]);
        if let Some(ref cl) = ccbin {
            // Directory containing cl.exe (nvcc accepts dir or cl path).
            let bindir = cl.parent().unwrap_or(cl.as_path());
            cmd.arg("-ccbin").arg(bindir);
        }
        cmd.args([
            "-Xcompiler",
            if cfg!(target_os = "windows") {
                "/MD"
            } else {
                "-fPIC"
            },
            "-I",
        ]);
        cmd.arg(&include_dir).arg(src).arg("-o").arg(&obj);
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn nvcc: {e}"));
        if !status.success() {
            panic!("nvcc failed compiling {}", src.display());
        }
        objects.push(obj);
    }

    // Archive into a static library via nvcc/nvlink or lib/ar.
    let lib_path = if cfg!(target_os = "windows") {
        let lib = out_dir.join(format!("{lib_name}.lib"));
        let mut args = vec!["/OUT:".to_string() + &lib.display().to_string()];
        for o in &objects {
            args.push(o.display().to_string());
        }
        let lib_exe = find_lib_exe().expect("lib.exe not found; install Visual Studio Build Tools");
        let status = Command::new(lib_exe)
            .args(&args)
            .status()
            .expect("failed to run lib.exe");
        if !status.success() {
            panic!("lib.exe failed to create {}", lib.display());
        }
        lib
    } else {
        let lib = out_dir.join(format!("lib{lib_name}.a"));
        let mut cmd = Command::new("ar");
        cmd.arg("rcs").arg(&lib);
        for o in &objects {
            cmd.arg(o);
        }
        let status = cmd.status().expect("failed to run ar");
        if !status.success() {
            panic!("ar failed to create {}", lib.display());
        }
        lib
    };

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static={lib_name}");
    println!("cargo:rustc-link-search=native={}", cuda_path.join("lib").join("x64").display());
    // Linux layout
    println!("cargo:rustc-link-search=native={}", cuda_path.join("lib64").display());
    println!("cargo:rustc-link-lib=cudart");

    // Force rebuild if library vanished
    let _ = lib_path;
}

fn find_cuda_path() -> Option<PathBuf> {
    for key in ["CUDA_PATH", "CUDA_HOME"] {
        if let Ok(p) = env::var(key) {
            let pb = PathBuf::from(p);
            if pb.join("bin").join(nvcc_name()).exists() {
                return Some(pb);
            }
        }
    }
    // PATH lookup
    if let Ok(output) = Command::new(if cfg!(target_os = "windows") {
        "where"
    } else {
        "which"
    })
    .arg(nvcc_name())
    .output()
    {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let first = stdout.lines().next()?;
            let nvcc = PathBuf::from(first.trim());
            // .../bin/nvcc -> toolkit root
            return nvcc.parent().and_then(|b| b.parent()).map(|p| p.to_path_buf());
        }
    }
    // Common Windows install roots
    let root = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
    if root.is_dir() {
        let mut versions: Vec<_> = std::fs::read_dir(root)
            .ok()?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.join("bin").join(nvcc_name()).exists())
            .collect();
        versions.sort();
        return versions.pop();
    }
    None
}

fn nvcc_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "nvcc.exe"
    } else {
        "nvcc"
    }
}

fn nvcc_path(cuda_path: &Path) -> PathBuf {
    cuda_path.join("bin").join(nvcc_name())
}

fn find_lib_exe() -> Option<PathBuf> {
    if let Ok(output) = Command::new("where").arg("lib.exe").output() {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(first) = stdout.lines().next() {
                return Some(PathBuf::from(first.trim()));
            }
        }
    }
    vswhere_find(r"**\Hostx64\x64\lib.exe")
}

fn find_msvc_cl() -> Option<PathBuf> {
    if let Ok(output) = Command::new("where").arg("cl.exe").output() {
        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            if let Some(first) = stdout.lines().next() {
                let p = PathBuf::from(first.trim());
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    vswhere_find(r"**\Hostx64\x64\cl.exe")
}

fn vswhere_find(pattern: &str) -> Option<PathBuf> {
    let vswhere = Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if !vswhere.exists() {
        return None;
    }
    let output = Command::new(vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-find",
            pattern,
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let first = stdout.lines().next()?;
    let p = PathBuf::from(first.trim());
    p.exists().then_some(p)
}
