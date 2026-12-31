use mind_engine::evolution::{Config, Session};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = Config {
        population: 4,
        parents: 2,
        elites: 1,
        immigrants: 0.25,
        generations: 3,
        patience: 0,
        ..Config::default()
    };
    let mut run = Session::new(config, vec![])?;
    while !run.stopped() {
        run.step(0)?;
    }
    let mut archive = run.finish("parity".into())?;
    archive.assess(16, 1)?;
    println!("{}", serde_json::to_string(&archive)?);
    Ok(())
}
