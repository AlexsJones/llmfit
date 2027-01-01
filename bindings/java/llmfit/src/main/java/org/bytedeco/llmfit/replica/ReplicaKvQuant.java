package org.bytedeco.llmfit.replica;
/** Pure-Java replica of Rust {@code KvQuant} (models.rs). */
public enum ReplicaKvQuant {
    Fp16("fp16", 2.0), Fp8("fp8", 1.0), Q8_0("q8_0", 34.0/32.0), Q4_0("q4_0", 18.0/32.0), TurboQuant("tq", 0.34);
    private final String label; private final double bpe;
    ReplicaKvQuant(String label, double bpe) { this.label = label; this.bpe = bpe; }
    public String label() { return label; }
    public double bytesPerElement() { return bpe; }
    public static ReplicaKvQuant parse(String s) {
        if (s == null) return Fp16;
        return switch (s.trim().toLowerCase(java.util.Locale.ROOT)) {
            case "fp16","f16","bf16","default","" -> Fp16;
            case "fp8","f8" -> Fp8;
            case "q8","q8_0","int8" -> Q8_0;
            case "q4","q4_0","int4" -> Q4_0;
            case "tq","turboquant" -> TurboQuant;
            default -> Fp16;
        };
    }
    public static ReplicaKvQuant[] all() { return values(); }
}
