use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn find_duckdb_lib_dir() -> Option<PathBuf> {
    if let Ok(dir) = env::var("DUCKDB_LIB_DIR") {
        let p = PathBuf::from(dir);
        if p.join("duckdb.dll").is_file() {
            return Some(p);
        }
    }
    let default_win = PathBuf::from(r"C:\Users\Public\duckdb-shared");
    if default_win.join("duckdb.dll").is_file() {
        return Some(default_win);
    }
    if let Ok(path_var) = env::var("PATH") {
        for entry in env::split_paths(&path_var) {
            if entry.join("duckdb.dll").is_file() {
                return Some(entry);
            }
        }
    }
    None
}

fn copy_if_needed(src: &Path, dst: &Path) {
    if let Ok(meta_src) = fs::metadata(src) {
        let needs_copy = match fs::metadata(dst) {
            Ok(meta_dst) => meta_dst.len() != meta_src.len(),
            Err(_) => true,
        };
        if needs_copy {
            let _ = fs::copy(src, dst);
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=DUCKDB_LIB_DIR");
    if env::var_os("CARGO_CFG_WINDOWS").is_none() {
        return;
    }
    let Some(lib_dir) = find_duckdb_lib_dir() else {
        return;
    };
    let dll_src = lib_dir.join("duckdb.dll");
    println!("cargo:rerun-if-changed={}", dll_src.display());
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    if let Ok(out_dir) = env::var("OUT_DIR") {
        let out_path = PathBuf::from(out_dir);
        copy_if_needed(&dll_src, &out_path.join("duckdb.dll"));
        println!("cargo:rustc-link-search=native={}", out_path.display());
        // OUT_DIR is target/<profile>/build/<crate>-<hash>/out -> ancestor(3) is target/<profile>
        if let Some(profile_dir) = out_path.ancestors().nth(3) {
            copy_if_needed(&dll_src, &profile_dir.join("duckdb.dll"));
            println!("cargo:rustc-link-search=native={}", profile_dir.display());
            let deps_dir = profile_dir.join("deps");
            let _ = fs::create_dir_all(&deps_dir);
            copy_if_needed(&dll_src, &deps_dir.join("duckdb.dll"));
        }
    }
}
