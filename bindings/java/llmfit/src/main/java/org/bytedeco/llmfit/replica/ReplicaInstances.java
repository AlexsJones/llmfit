package org.bytedeco.llmfit.replica;
import java.util.*;
/** Pure-Java replica of concurrency.rs instance_pools / estimate_instances (pack at 98% quant_budget). */
public final class ReplicaInstances {
    private ReplicaInstances() {}
    public record Pools(String kind, String basis, List<Double> poolsGb, boolean pooledFallback) {}
    public record Row(String quant, double perInstanceGb, long instances, boolean pooled, double leftOverGb, List<Long> perPool) {}
    public record Estimate(long requestedContext, long effectiveContext, boolean clamped, long nativeContext,
            ReplicaKvQuant kvQuant, String poolKind, List<Double> poolsGb, boolean pooledFallback, List<Row> rows) {}
    public static double quantBudget(double poolGb) { return Math.max(0.0, poolGb) * 0.98; }
    public static Pools poolsFor(ReplicaSystemSpecs specs, String runMode) {
        if ("CpuOnly".equals(runMode) || !specs.hasGpu()) {
            return new Pools("SystemRam", "Free", List.of(Math.max(0.0, specs.availableRamGb())), false);
        }
        if (specs.unifiedMemory()) {
            double pool = specs.gpuVramPerCardGb() > 0 ? specs.gpuVramPerCardGb() : specs.totalRamGb();
            return new Pools("UnifiedMemory", "Capacity", List.of(pool), false);
        }
        List<Double> pools = new ArrayList<>();
        for (long i = 0; i < specs.gpuCount(); i++) pools.add(specs.gpuVramPerCardGb());
        if (pools.isEmpty()) return new Pools("SystemRam", "Free", List.of(Math.max(0.0, specs.availableRamGb())), false);
        // Discrete cards without free-VRAM reports use capacity pools; pooled fallback allowed.
        return new Pools("GpuCards", "Capacity", List.copyOf(pools), pools.size() > 1);
    }
    public static Estimate estimateFit(ReplicaLlmModel model, ReplicaSystemSpecs specs, String[] quants,
                                       ReplicaKvQuant kv, long requestedContext, Long contextCap) {
        long ceiling = contextCap != null ? Math.min(contextCap, model.contextLength()) : model.contextLength();
        long eff = Math.min(Math.max(0, requestedContext), ceiling);
        String mode = specs.hasGpu() ? "Gpu" : "CpuOnly";
        Pools pools = poolsFor(specs, mode);
        List<Row> rows = new ArrayList<>();
        String[] qs = (quants == null || quants.length == 0) ? new String[]{"Q4_K_M"} : quants;
        for (String q : qs) {
            double per = model.estimateMemoryGbWithKv(q, eff, kv);
            rows.add(pack(pools.poolsGb(), per, pools.pooledFallback(), q));
        }
        return new Estimate(requestedContext, eff, requestedContext > ceiling, model.contextLength(), kv,
                pools.kind(), pools.poolsGb(), pools.pooledFallback(), List.copyOf(rows));
    }
    static Row pack(List<Double> poolsGb, double perInstanceGb, boolean pooledFallback, String quant) {
        double total = poolsGb.stream().mapToDouble(p -> Math.max(0.0, p)).sum();
        if (!(perInstanceGb > Double.MIN_VALUE)) return new Row(quant, perInstanceGb, 0, false, total, List.of());
        List<Long> perPool = new ArrayList<>();
        long instances = 0;
        for (double p : poolsGb) { long n = (long) Math.floor(quantBudget(p) / perInstanceGb); perPool.add(n); instances += n; }
        if (instances == 0 && pooledFallback && poolsGb.size() > 1) {
            long pooled = (long) Math.floor(quantBudget(total) / perInstanceGb);
            if (pooled > 0) return new Row(quant, perInstanceGb, pooled, true, Math.max(0.0, total - pooled * perInstanceGb), List.of());
        }
        double leftover = 0;
        for (int i = 0; i < poolsGb.size(); i++) leftover += Math.max(0.0, poolsGb.get(i) - perPool.get(i) * perInstanceGb);
        return new Row(quant, perInstanceGb, instances, false, leftover, List.copyOf(perPool));
    }
}
