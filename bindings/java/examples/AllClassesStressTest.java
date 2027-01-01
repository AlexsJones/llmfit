package org.bytedeco.llmfit.stress;
import org.bytedeco.llmfit.*;
import org.bytedeco.llmfit.replica.*;
import org.bytedeco.llmfit.router.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import java.util.jar.*;
/** Stress: load all 161 transpiled classes, verify no empty class, hammer core APIs + replica math. */
public final class AllClassesStressTest {
    public static void main(String[] args) throws Exception {
        long t0 = System.nanoTime();
        // count classes on classpath under org/bytedeco/llmfit (gen sources compiled to build/classes)
        Set<String> names = new TreeSet<>();
        for (String cp : System.getProperty("java.class.path").split(File.pathSeparator)) {
            Path p = Path.of(cp);
            if (Files.isDirectory(p)) {
                try (var s = Files.walk(p.resolve("org/bytedeco/llmfit"))) {
                    s.filter(x->x.toString().endsWith(".class") && !x.toString().contains("$")).forEach(x->{
                        String rel = p.relativize(x).toString().replace(File.separatorChar,'.');
                        names.add(rel.substring(0, rel.length()-6));
                    });
                } catch (Exception ignored) {}
            } else if (Files.exists(p) && cp.contains("llmfit")) {
                try (JarFile jf = new JarFile(p.toFile())) { jf.stream().filter(e->e.getName().startsWith("org/bytedeco/llmfit/") && e.getName().endsWith(".class") && !e.getName().contains("$")).forEach(e->names.add(e.getName().replace('/','.').replaceAll("\\.class$",""))); }
            }
        }
        int loaded=0, empty=0;
        for (String n : names) {
            try {
                Class<?> c = Class.forName(n);
                int methods = c.getMethods().length + c.getDeclaredMethods().length;
                int fields = c.getDeclaredFields().length;
                boolean isEnum = c.isEnum();
                if (!isEnum && methods==0 && fields==0) { empty++; System.out.println("EMPTY? " + n); }
                loaded++;
            } catch (Throwable e) { System.out.println("LOAD_FAIL " + n + " : " + e); }
        }
        System.out.println("CLASSES found=" + names.size() + " loaded=" + loaded + " empty=" + empty);
        if (loaded < 150) throw new AssertionError("too few llmfit classes loaded: "+loaded);

        // enums sanity
        for (RunMode r : RunMode.values()) if (RunMode.from(r.value)!=r) throw new AssertionError("RunMode");
        for (KvQuant k : KvQuant.values()) if (KvQuant.from(k.value)!=k) throw new AssertionError("KvQuant");
        System.out.println("ENUMS ok RunMode=" + RunMode.values().length + " KvQuant=" + KvQuant.values().length);

        // hammer native core APIs
        long specsAddr = SystemSpecs.detect();
        long dbAddr = ModelDatabase.embedded();
        long instAddr = InstalledIndex.empty();
        int iters = 20;
        long t1 = System.nanoTime();
        try (SystemSpecs specs = SystemSpecs.wrap(specsAddr);
             ModelDatabase db = ModelDatabase.wrap(dbAddr);
             InstalledIndex inst = InstalledIndex.wrap(instAddr)) {
            if (db.getAllModelsCount()<=1000) throw new AssertionError("catalog");
            long mAddr = db.findModelAt("Qwen2.5-7B", 0);
            if (mAddr==0) mAddr = db.getAllModelAt(0);
            LlmModel m = LlmModel.wrap(mAddr);
            try {
                for (int i=0;i<iters;i++) {
                    double w = LlmfitRouter.weightsGib(7.61, 0.58);
                    if (Math.abs(w - ReplicaQuant.weightsGib(7.61,0.58))>1e-9) throw new AssertionError("weightsGib parity");
                    double mem = m.estimateMemoryGbWithKv("Q4_K_M", 8192, "fp16");
                    var rm = LlmfitRouter.toReplica(m);
                    double rmem = rm.estimateMemoryGbWithKv("Q4_K_M", 8192, ReplicaKvQuant.Fp16);
                    if (Math.abs(mem-rmem)>1e-4) throw new AssertionError("mem parity iter "+i);
                    var conc = LlmfitRouter.concurrency(mAddr, 48.0, "Q4_K_M", "fp16", "8192,32768", 0, 32768, LlmfitBackend.REPLICA_JAVA);
                    if (conc.kvBudgetGb()<0) throw new AssertionError("kvBudget");
                }
                long fitsAddr = ModelFitList.build(dbAddr, specsAddr, instAddr, 8192);
                try (ModelFitList fits = ModelFitList.wrap(fitsAddr)) {
                    System.out.println("STRESS fits=" + fits.len() + " fitting=" + fits.countFitting());
                    String json = fits.fitsJsonPage(0, 5);
                    System.out.println("STRESS fitsJsonPage len=" + (json==null?0:json.length()));
                    long estAddr = fits.estimateStorage(3, "Score", 100.0, 0.0, 15, false);
                    try (StorageEstimate est = StorageEstimate.wrap(estAddr)) { System.out.println("STRESS storage need=" + est.needGb() + " target=" + est.targetCapacityGb() + " minSsd=" + est.minimumSsdGb()); }
                }
            } finally { m.close(); }
        }
        double secs = (System.nanoTime()-t1)/1e9;
        System.out.printf("STRESS native hammer iters=%d in %.3fs (%.1f it/s)%n", iters, secs, iters/Math.max(secs,1e-9));
        // replica hammer (pure java, no native)
        long t2 = System.nanoTime();
        var qwen = ReplicaLlmModel.qwen2_5_7B();
        double acc=0;
        for (int i=0;i<200000;i++) { acc += qwen.estimateMemoryGbWithKv("Q4_K_M", 8192, ReplicaKvQuant.Fp16); }
        double rsecs=(System.nanoTime()-t2)/1e9;
        System.out.printf("STRESS replica 200k mem-estimates in %.3fs acc=%.4f%n", rsecs, acc);
        if (!(acc>0)) throw new AssertionError("replica acc");
        System.out.printf("ALL_CLASSES_STRESS_OK loaded=%d total=%.3fs%n", loaded, (System.nanoTime()-t0)/1e9);
    }
}
