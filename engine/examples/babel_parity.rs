//! Emit browser-independent Q8 identities, inference and search output.

#[path = "../tests/support/babel_fixture.rs"]
mod fixture;

use mind_engine::search::{SearchSession, SearchStatus};
use serde_json::json;
use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reference = fixture::reference();
    let mut models = Vec::new();
    for entry in reference["models"].as_array().unwrap() {
        let mind = fixture::model(entry);
        let tokens: Vec<u8> = serde_json::from_value(entry["tokens"].clone())?;
        let mut digest = Sha256::new();
        for &value in mind.forward(&tokens)?.last().unwrap() {
            digest.update(value.to_le_bytes());
        }
        models.push(json!({"id": mind.address().model_id(), "hash": mind.hash_weights(),
            "logits": format!("{:x}", digest.finalize()), "bytes": mind.generate_text("Babel", 6, false)}));
    }
    let mut searches = Vec::new();
    for entry in reference["searches"].as_array().unwrap() {
        let mut session = SearchSession::new_babel(fixture::search(entry))?;
        for _ in 0..1000 {
            if session.progress().status != SearchStatus::Running {
                break;
            }
            session.step(7, || 0.0);
        }
        assert_eq!(session.progress().status, SearchStatus::Completed);
        searches.push(json!({"progress": session.progress(), "results": session.results()}));
    }
    println!("{}", json!({"models": models, "searches": searches}));
    Ok(())
}
