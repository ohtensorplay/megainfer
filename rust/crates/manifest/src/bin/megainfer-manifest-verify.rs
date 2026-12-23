use std::env;
use std::process::ExitCode;

use megainfer_manifest::verify_manifest_package;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: megainfer-manifest-verify [--no-weight-check] <package_path>");
        return ExitCode::from(2);
    }
    let mut check_weights = true;
    let mut target = None;
    for arg in args {
        if arg == "--no-weight-check" {
            check_weights = false;
        } else {
            target = Some(arg);
        }
    }
    let Some(path) = target else {
        eprintln!("error: missing package_path");
        return ExitCode::from(2);
    };
    match verify_manifest_package(&path, check_weights) {
        Ok((_manifest, report)) => {
            println!(
                "OK model_type={} digest={} weights={} kernels={} safetensors_checked={}",
                report.model_type,
                report.manifest_digest,
                report.num_weights,
                report.num_kernels_verified,
                report.safetensors_checked
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
