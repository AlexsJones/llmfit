package org.bytedeco.llmfit.router;
/** Unified llmfit backend selector. Default is the transpiled Rust JNI version. */
public enum LlmfitBackend { TRANSPILED_RUST, REPLICA_JAVA }
