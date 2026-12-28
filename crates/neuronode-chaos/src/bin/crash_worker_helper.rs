//! Helper subprocess for the mid-step `SIGKILL` crash-recovery chaos test.
//!
//! Opens the SQLite WAL database, commits step 1, starts an active lease for step 2,
//! creates an orphan shared-memory segment recorded in `shm_leases`, prints `READY <name>`,
//! and sleeps until killed with `SIGKILL`.

use std::io::Write;
use std::time::Duration;

use neuronode_ipc::paths::make_shm_name;
use neuronode_ipc::shm::ShmBackend;
use neuronode_ipc::state::StateStore;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: crash-worker-helper <db_path> <shm_dir>");
        std::process::exit(2);
    }
    let db_path = &args[1];
    let shm_dir = &args[2];
    let pid = std::process::id();

    let state = StateStore::open(db_path).expect("open WAL db");
    let backend = ShmBackend::with_dir(shm_dir);

    // Step 1 commits cleanly before crash.
    state
        .begin_step_lease("chaos-job", 1, 1, pid)
        .expect("begin step 1");
    state
        .commit_step_lease("chaos-job", 1, 1, 2.0, 120.0)
        .expect("commit step 1");

    // Step 2 stays active and holds an active SHM segment when SIGKILL strikes.
    state
        .begin_step_lease("chaos-job", 1, 2, pid)
        .expect("begin step 2");
    let payload = vec![0xEEu8; 4096];
    let digest = *blake3::hash(&payload).as_bytes();
    let shm_name = make_shm_name(999, &digest);
    let mut region = backend
        .create(&shm_name, payload.len())
        .expect("create shm");
    region.write_bytes(&payload).expect("write shm");
    // Simulate OS leaving segment behind on SIGKILL.
    region.keep_alive_on_drop();
    state
        .record_shm_lease(&shm_name, payload.len() as u64, pid, "chaos-job", 2)
        .expect("record shm lease");

    println!("READY {shm_name}");
    std::io::stdout().flush().expect("flush stdout");

    loop {
        std::thread::sleep(Duration::from_secs(10));
    }
}
