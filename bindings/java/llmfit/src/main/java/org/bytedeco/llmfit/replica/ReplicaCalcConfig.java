package org.bytedeco.llmfit.replica;
/** Pure-Java replica of Rust CalcConfig defaults (fit.rs): efficiency 0.55, factors gpu1.0/tp0.9/moe0.8/offload0.5/cpu0.3. */
public record ReplicaCalcConfig(double efficiency, long contextCap, double gpuFactor, double tpFactor,
        double moeOffloadFactor, double cpuOffloadFactor, double cpuOnlyFactor,
        double gpuBandwidthGbpsOverride, double ddrBandwidthGbps, double gpuComputeTflopsFp16) {
    public ReplicaCalcConfig {
        if (!(efficiency > 0)) efficiency = 0.55;
    }
    public static ReplicaCalcConfig defaults() { return new ReplicaCalcConfig(0.55, -1, 1.0, 0.9, 0.8, 0.5, 0.3, 0, 0, 0); }
    public ReplicaCalcConfig withEfficiency(double e) { return new ReplicaCalcConfig(e, contextCap, gpuFactor, tpFactor, moeOffloadFactor, cpuOffloadFactor, cpuOnlyFactor, gpuBandwidthGbpsOverride, ddrBandwidthGbps, gpuComputeTflopsFp16); }
    public ReplicaCalcConfig withContextCap(long c) { return new ReplicaCalcConfig(efficiency, c, gpuFactor, tpFactor, moeOffloadFactor, cpuOffloadFactor, cpuOnlyFactor, gpuBandwidthGbpsOverride, ddrBandwidthGbps, gpuComputeTflopsFp16); }
    public ReplicaCalcConfig withCpuOnlyFactor(double f) { return new ReplicaCalcConfig(efficiency, contextCap, gpuFactor, tpFactor, moeOffloadFactor, cpuOffloadFactor, f, gpuBandwidthGbpsOverride, ddrBandwidthGbps, gpuComputeTflopsFp16); }
    public ReplicaCalcConfig withBandwidths(double gpuBw, double ddrBw, double tflops) { return new ReplicaCalcConfig(efficiency, contextCap, gpuFactor, tpFactor, moeOffloadFactor, cpuOffloadFactor, cpuOnlyFactor, gpuBw, ddrBw, tflops); }
    public double runModeFactor(String runMode) {
        if (runMode == null) return gpuFactor;
        return switch (runMode.toLowerCase(java.util.Locale.ROOT).replace("_","").replace("runmode","")) {
            case "gpu" -> gpuFactor;
            case "tensorparallel","tp" -> tpFactor;
            case "moeoffload" -> moeOffloadFactor;
            case "cpuoffload" -> cpuOffloadFactor;
            case "cpuonly" -> cpuOnlyFactor;
            default -> gpuFactor;
        };
    }
    /** Bandwidth roofline: tokens/s ~= bandwidth GB/s * efficiency * factor / bytes-per-token(weights). */
    public double estimateTps(double paramsB, String quant, String runMode, double poolBandwidthGbps) {
        double bw = poolBandwidthGbps > 0 ? poolBandwidthGbps : (gpuBandwidthGbpsOverride > 0 ? gpuBandwidthGbpsOverride : 50.0);
        double bytesPerToken = Math.max(0.01, paramsB * ReplicaQuant.quantBpp(quant));
        return bw * efficiency * runModeFactor(runMode) / bytesPerToken;
    }
}
