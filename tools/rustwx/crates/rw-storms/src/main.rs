fn main() -> std::process::ExitCode {
    rw_storms::main(std::env::args().skip(1).filter(|word| word != "--storms").collect())
}
