package org.bytedeco.llmfit.replica;
import java.util.*;
/** Pure-Java replica of Rust concurrency.rs estimate_concurrency / estimate_with_weights. */
public final class ReplicaConcurrency {
    private ReplicaConcurrency() {}
    public record Slot(long requestedContext, long effectiveContext, boolean clamped, double perSessionKvGb, long maxSessions) {}
    public record Estimate(double poolGb, double weightsResidentGb, double kvBudgetGb, double perSessionRecurrentGb,
                           String quant, ReplicaKvQuant kvQuant, long nativeContext, List<Slot> ladder) {
        public OptionalLong maxContextFor(long users) {
            return ladder.stream().filter(s -> s.maxSessions() >= users).mapToLong(Slot::effectiveContext).max();
        }
    }
    public static Estimate estimate(ReplicaLlmModel model, double poolGb, String quant, ReplicaKvQuant kv,
                                    long[] contexts, String runMode, Long contextCap) {
        double weights = ("MoeOffload".equals(runMode) || "moeoffload".equalsIgnoreCase(runMode))
                ? model.moeActiveMemoryGb(quant, 0, ReplicaKvQuant.Fp16) : model.estimateMemoryGb(quant, 0);
        // estimate_with_weights: resident = estimate(quant,0) (kv at 0 is 0), budget = max(0,pool-weights)
        double kvBudget = Math.max(0.0, poolGb - weights);
        long ceiling = contextCap != null ? Math.min(contextCap, model.contextLength()) : model.contextLength();
        double recurrent = model.recurrentStateEstimateGb();
        List<Slot> ladder = new ArrayList<>();
        if (contexts == null || contexts.length == 0) contexts = new long[]{8192};
        for (long req : contexts) {
            long eff = Math.min(req, ceiling);
            double perKv = model.kvCacheGb(eff, kv);
            double perTotal = perKv + recurrent;
            long sessions = perTotal > Double.MIN_VALUE ? (long) Math.floor(kvBudget / perTotal) : 0;
            ladder.add(new Slot(req, eff, req > ceiling, perKv, Math.max(0, sessions)));
        }
        return new Estimate(poolGb, weights, kvBudget, recurrent, quant, kv, model.contextLength(), List.copyOf(ladder));
    }
}
