# llmfit — Java bindings

Full nativebridge transpilation of `llmfit-core` **1.1.27** to Java
(`org.bytedeco.llmfit`, 161 classes, 879 C-ABI functions), plus a pure-Java
replica and a unified router (default: transpiled Rust).

```xml
<dependency>
  <groupId>org.bytedeco</groupId>
  <artifactId>llmfit</artifactId>
  <version>1.1.27-1.5.14</version>
</dependency>
```

See [doc/USAGE.md](doc/USAGE.md) for layout, fusion with
tokenizers/hf-hub/safetensors/PyTorch, parity numbers and build scripts.
