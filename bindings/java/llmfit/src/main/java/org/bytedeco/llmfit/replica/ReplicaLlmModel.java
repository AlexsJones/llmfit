package org.bytedeco.llmfit.replica;
/**
 * Pure-Java replica of Rust {@code LlmModel} memory math (models.rs):
 * estimate_disk_gb = params_b * quant_bpp; estimate_memory_gb_with_kv =
 * weights_gib(params,bpp) + kv_cache_gb + 0.5 overhead; precise KV path
 * 2*n_kv_heads*head_dim*ctx*bpe*full_layers/GiB, else coarse
 * 0.000008*params*ctx*(bpe/2)*compressible_fraction. Recurrent:
 * linear_layers(from attention layout)*hidden*640/GiB.
 * {@code compressibleFraction < 0} means no layout (fraction 1.0);
 * {@code fullAttentionLayers < 0} means all hidden layers are full.
 */
public record ReplicaLlmModel(
        String name, String provider, double paramsB, long contextLength, String defaultQuant,
        int numHiddenLayers, int numKvHeads, int numAttentionHeads, int headDim, int hiddenSize,
        boolean moe, double activeParamsB, int linearLayers,
        double compressibleFraction, int fullAttentionLayers) {
    public ReplicaLlmModel {
        if (name == null || name.isBlank()) throw new IllegalArgumentException("name");
        if (!(paramsB > 0)) throw new IllegalArgumentException("paramsB must be > 0");
        if (contextLength <= 0) contextLength = 8192;
        if (defaultQuant == null || defaultQuant.isBlank()) defaultQuant = "Q4_K_M";
        if (Double.isNaN(compressibleFraction) || compressibleFraction < 0) compressibleFraction = 1.0;
        if (compressibleFraction > 1.0) compressibleFraction = 1.0;
    }
    /** Backward-compatible constructor: dense (no attention layout). */
    public ReplicaLlmModel(String name, String provider, double paramsB, long contextLength, String defaultQuant,
            int numHiddenLayers, int numKvHeads, int numAttentionHeads, int headDim, int hiddenSize,
            boolean moe, double activeParamsB, int linearLayers) {
        this(name, provider, paramsB, contextLength, defaultQuant, numHiddenLayers, numKvHeads,
                numAttentionHeads, headDim, hiddenSize, moe, activeParamsB, linearLayers, -1.0, -1);
    }
    public static ReplicaLlmModel qwen2_5_7B() {
        return new ReplicaLlmModel("Qwen/Qwen2.5-7B-Instruct", "Qwen", 7.61, 32768, "Q4_K_M", 28, 4, 28, 128, 3584, false, 0, 0);
    }
    public static ReplicaLlmModel qwen3_5_0_8B() {
        return new ReplicaLlmModel("Qwen/Qwen3.5-0.8B", "Qwen", 0.8, 262144, "Q4_K_M", 24, 2, 16, 128, 1024, false, 0, 0);
    }
    public double estimateDiskGb(String quant) { return paramsB * ReplicaQuant.quantBpp(quant); }
    public double kvCacheGb(long ctx, ReplicaKvQuant kv) {
        long c = Math.max(0, ctx);
        if (kv == null) kv = ReplicaKvQuant.Fp16;
        if (numHiddenLayers > 0 && headDim > 0) {
            int kvHeads = numKvHeads > 0 ? numKvHeads : (numAttentionHeads > 0 ? numAttentionHeads : 8);
            int fullLayers = fullAttentionLayers >= 0 ? fullAttentionLayers : numHiddenLayers;
            double totalBytes = 2.0 * kvHeads * headDim * c * kv.bytesPerElement() * fullLayers;
            return totalBytes / ReplicaQuant.BYTES_PER_GIB;
        }
        double baselineFp16 = 0.000008 * paramsB * c;
        return baselineFp16 * compressibleFraction * (kv.bytesPerElement() / 2.0);
    }
    public double estimateMemoryGbWithKv(String quant, long ctx, ReplicaKvQuant kv) {
        return ReplicaQuant.weightsGib(paramsB, ReplicaQuant.quantBpp(quant)) + kvCacheGb(ctx, kv) + 0.5;
    }
    public double estimateMemoryGb(String quant, long ctx) { return estimateMemoryGbWithKv(quant, ctx, ReplicaKvQuant.Fp16); }
    public double recurrentStateEstimateGb() {
        if (linearLayers <= 0 || hiddenSize <= 0) return 0.0;
        return (double) linearLayers * hiddenSize * 640.0 / ReplicaQuant.BYTES_PER_GIB;
    }
    public String bestQuantForBudget(double budgetGb, long ctx, ReplicaKvQuant kv) {
        for (String q : ReplicaQuant.HIERARCHY) {
            if (estimateMemoryGbWithKv(q, ctx, kv) <= budgetGb) return q;
        }
        return "Q2_K";
    }
    /** MoE resident estimate when active params known, else full memory. */
    public double moeActiveMemoryGb(String quant, long ctx, ReplicaKvQuant kv) {
        if (moe && activeParamsB > 0) {
            return ReplicaQuant.weightsGib(activeParamsB, ReplicaQuant.quantBpp(quant)) + kvCacheGb(ctx, kv) + 0.5;
        }
        return estimateMemoryGbWithKv(quant, ctx, kv);
    }
}
