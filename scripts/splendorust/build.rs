fn main() {
    cxx_build::bridge("match.rs")
        .include(".")
        .std("c++17")
        .compile("match-bridge");
    println!("cargo:rerun-if-changed=match.rs");
    println!("cargo:rerun-if-changed=player.hpp");
}
