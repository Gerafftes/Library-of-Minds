//! Emit actual native search results for direct comparison with WebAssembly.

#[path = "../tests/support/search_fixture.rs"]
mod fixture;

use mind_engine::search::{SearchSession, SearchStatus};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut results = Vec::new();
    for case in fixture::cases() {
        let mut session = SearchSession::new(fixture::config(&case["config"]))?;
        for _ in 0..10_000 {
            if session.progress().status != SearchStatus::Running {
                break;
            }
            session.step(7, || 0.0);
        }
        assert_ne!(
            session.progress().status,
            SearchStatus::Running,
            "fixture did not finish"
        );
        results.push(json!({"name": case["name"], "progress": session.progress(), "results": session.results()}));
    }
    println!("{}", serde_json::to_string(&results)?);
    Ok(())
}
