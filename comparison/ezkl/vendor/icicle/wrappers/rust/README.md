### Rust Bindings

`icicle-core` defines all interfaces, macros and common methods.

`icicle-cuda-runtime` defines `DeviceContext` which can be used to manage a specific GPU as well as wrapping common CUDA methods.

`icicle-bn254` implements the BN254 curve using the interfaces and macros from `icicle-core`. Its [build script](./icicle-curves/icicle-bn254/build.rs) links the CUDA libraries.

## Building a curve and running tests

Enter a curve implementation.

```
cd icicle-curves/icicle-bn254
```

To build 

```sh
cargo build --release
```

The build may take a while because we are also building the CUDA libraries for the selected curve.

To run test

```sh
cargo test
```
