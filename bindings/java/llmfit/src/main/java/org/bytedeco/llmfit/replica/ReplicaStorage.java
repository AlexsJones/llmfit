package org.bytedeco.llmfit.replica;
import java.util.*;
/** Pure-Java replica of storage.rs estimate_storage: need=os+library+scratch, target=need/(1-headroom/100), SSD tiers. */
public final class ReplicaStorage {
    private ReplicaStorage() {}
    public static final long[] SSD_TIERS_GB = {256, 512, 1000, 2000, 4000, 8000, 16000};
    public record Row(String name, String bestQuant, String fitLevel, double score, double diskSizeGb, long effectiveContext) {}
    public record Estimate(String selection, long keepRequested, long selectedCount, long eligibleCount, boolean perfect,
            List<Row> models, double libraryGb, double osReserveGb, double downloadScratchGb, long headroomPercent,
            double needGb, double targetCapacityGb, long minimumSsdGb, long suggestedSsdGb, List<String> warnings) {}
    public record FitRow(String name, String bestQuant, String fitLevel, double score, ReplicaLlmModel model, long effectiveContext, double diskFallback) {
        public FitRow(String n,String q,String f,double s,ReplicaLlmModel m,long c){this(n,q,f,s,m,c,m==null?0:m.estimateDiskGb(q));}
    }
    public static OptionalLong nextTier(double needGb) {
        for (long t : SSD_TIERS_GB) if (t >= needGb) return OptionalLong.of(t);
        return OptionalLong.empty();
    }
    public static double parseStorageSizeGb(String input) {
        if (input == null) throw new IllegalArgumentException("Invalid storage size");
        String s = input.trim().toLowerCase(java.util.Locale.ROOT);
        int split = 0; while (split < s.length() && (Character.isDigit(s.charAt(split)) || s.charAt(split) == '.')) split++;
        double n; try { n = Double.parseDouble(s.substring(0, split)); } catch (Exception e) { throw new IllegalArgumentException("Invalid storage size '" + input + "'"); }
        String suf = s.substring(split).trim();
        double scale = switch (suf) {
            case "", "g", "gb" -> 1.0;
            case "m", "mb" -> 0.001;
            case "t", "tb" -> 1000.0;
            case "mib" -> 1048576.0 / 1e9;
            case "gib" -> 1073741824.0 / 1e9;
            case "tib" -> 1099511627776.0 / 1e9;
            default -> throw new IllegalArgumentException("Invalid storage size '" + input + "'");
        };
        double gb = n * scale;
        if (!Double.isFinite(gb) || gb < 0) throw new IllegalArgumentException("Invalid storage size '" + input + "'");
        return gb;
    }
    public static Estimate estimate(List<FitRow> fits, long keep, String selection, double osReserveGb,
                                    double scratchFixedGb, long headroomPercent, boolean perfect) {
        if (keep < 1) throw new IllegalArgumentException("--keep must be at least 1");
        if (!Double.isFinite(osReserveGb) || osReserveGb < 0) throw new IllegalArgumentException("OS reserve must be finite and non-negative");
        double scratchFixed = scratchFixedGb;
        if (scratchFixedGb > 0 && (!Double.isFinite(scratchFixedGb) || scratchFixedGb < 0)) throw new IllegalArgumentException("Download scratch");
        if (headroomPercent >= 100 || headroomPercent < 0) throw new IllegalArgumentException("--headroom must be between 0 and 99 percent");
        // dedupe by name (first wins, deterministic like BTreeMap), filter TooTight / perfect-only
        Map<String, FitRow> unique = new TreeMap<>();
        for (FitRow f : fits) {
            if ("TooTight".equals(f.fitLevel())) continue;
            if (perfect && !"Perfect".equals(f.fitLevel())) continue;
            double disk = f.model() != null ? f.model().estimateDiskGb(f.bestQuant()) : f.diskFallback();
            if (!(disk > 0) || !Double.isFinite(disk)) throw new IllegalArgumentException("Invalid weight estimate for '" + f.name() + "'");
            if (!Double.isFinite(f.score())) throw new IllegalArgumentException("Invalid ranking score for '" + f.name() + "'");
            unique.putIfAbsent(f.name(), f);
        }
        long eligible = unique.size();
        List<FitRow> ranked = new ArrayList<>(unique.values());
        ranked.sort(Comparator.comparingDouble(FitRow::score).reversed().thenComparing(FitRow::name));
        boolean largest = selection != null && selection.toLowerCase(java.util.Locale.ROOT).contains("larg");
        if (largest) ranked.sort(Comparator.comparingDouble((FitRow f) -> f.model() != null ? f.model().estimateDiskGb(f.bestQuant()) : f.diskFallback()).reversed());
        List<Row> models = new ArrayList<>();
        for (FitRow f : ranked) {
            if (models.size() >= keep) break;
            double disk = f.model() != null ? f.model().estimateDiskGb(f.bestQuant()) : f.diskFallback();
            models.add(new Row(f.name(), f.bestQuant(), f.fitLevel(), f.score(), disk, f.effectiveContext()));
        }
        double library = models.stream().mapToDouble(Row::diskSizeGb).sum();
        double scratch = models.isEmpty() ? 0.0 : (scratchFixedGb > 0 ? scratchFixedGb : models.stream().mapToDouble(Row::diskSizeGb).max().orElse(0));
        double need = osReserveGb + library + scratch;
        double target = need / (1.0 - headroomPercent / 100.0);
        if (!Double.isFinite(need) || !Double.isFinite(target)) throw new IllegalArgumentException("Storage requirement exceeds the supported numeric range");
        List<String> warnings = new ArrayList<>();
        long minSsd = -1, suggSsd = -1;
        if (models.isEmpty()) warnings.add("No runnable models match the filters; no SSD recommendation was made");
        else {
            if (models.size() < keep) warnings.add("Requested " + keep + " models, but only " + models.size() + " are eligible");
            minSsd = nextTier(need).orElse(-1); suggSsd = nextTier(target).orElse(-1);
            if (suggSsd < 0) warnings.add("No listed SSD tier is large enough for the requested headroom; use target_capacity_gb to size a larger drive");
        }
        String sel = largest ? "Largest" : "Score";
        return new Estimate(sel, keep, models.size(), eligible, perfect, List.copyOf(models), library, osReserveGb, scratch,
                headroomPercent, need, target, minSsd, suggSsd, List.copyOf(warnings));
    }}
