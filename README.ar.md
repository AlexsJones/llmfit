# llmfit

<p align="center">
  <img src="assets/icon.svg" alt="أيقونة llmfit" width="128" height="128">
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <b>العربية</b> ·
  <a href="README.zh.md">中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.de.md">Deutsch</a>
</p>

<p align="center">
  <a href="https://github.com/AlexsJones/llmfit/actions/workflows/ci.yml"><img src="https://github.com/AlexsJones/llmfit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://crates.io/crates/llmfit"><img src="https://img.shields.io/crates/v/llmfit.svg" alt="Crates.io"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="الترخيص"></a>
  <a href="https://about.signpath.io"><img src="https://img.shields.io/badge/SignPath-signed-brightgreen?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNiIgaGVpZ2h0PSIxNiIgZmlsbD0id2hpdGUiIHZpZXdCb3g9IjAgMCAxNiAxNiI+PHBhdGggZD0iTTEwLjA2NyA0LjU2N2wtNC43MzQgNC43MzMtMS40LTEuNGExIDEgMCAwIDAtMS40MTQgMS40MTRsMi4xIDIuMWExIDEgMCAwIDAgMS40MTQgMGw1LjQ0LTUuNDRhMSAxIDAgMCAwLTEuNDE0LTEuNDE0eiIvPjwvc3ZnPg==" alt="Signed with SignPath"></a>
</p>
<p align="center">
  <a href="https://trendshift.io/repositories/21325?utm_source=repository-badge&amp;utm_medium=badge&amp;utm_campaign=badge-repository-21325" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/repositories/21325" alt="AlexsJones%2Fllmfit | Trendshift" width="250" height="55"/></a>
</p>

<div dir="rtl">

اكتشف نماذج اللغة الكبيرة (LLMs) مفتوحة المصدر التي يمكن لأجهزتك تشغيلها بسلاسة. يفحص `llmfit` المعالج المركزي (CPU)، وذاكرة النظام (RAM)، ووحدات معالجة الرسوميات (GPU)، وذاكرة الرسوميات (VRAM)، وإعدادات المعجلات (accelerators) ليوصي بنماذج عبر صيغ التكميم (quantizations) الشائعة.

**🖧 جديد: وضع العنقود (cluster mode) — خطّط لما يقدّمه عنقود وحدات معالجة الرسوميات الخاص بك، قبل تشغيله.** وجّه llmfit نحو عنقود Kubernetes (`llmfit cluster init --kubernetes`)، أو لوحة تحكم Ray، أو ملف `cluster.toml` مكتوب يدويًا. يرتّب متغيّرات (variants) عائلة النماذج التي يمكن تقديمها عبر vLLM مقابل وحدات معالجة الرسوميات المتاحة حاليًا، ويوزع نموذجًا واحدًا كنسخ مكرّرة (replicas)، أو يجمع عدة نماذج مختلفة على نفس العُقد (nodes)، ويعرض وحدات معالجة الرسوميات التي يشغلها كل نموذج مع تقدير لعدد الجلسات المتزامنة. اضغط `K` في واجهة الطرفية (TUI)، أو شغّل `llmfit cluster plan <family>` أو `llmfit cluster place -w <model> -w <model>`. [اقرأ دليل العنقود ←](docs/cluster.md)

<p align="center">
  <img src="assets/cluster.gif" alt="تخطيط العنقود: البحث عن GLM-5.3، وترتيب متغيراته عبر مجموعة من 8 عقد B200، وتوزيعها كنسخ مكرّرة، ثم إضافة نموذجين آخرين لمشاركة وحدات معالجة الرسوميات">
</p>

<p align="center">
  <img src="assets/cluster-plan-several.png" alt="صفحة تخطيط العنقود: ثلاثة نماذج تشارك عنقودًا واحدًا، كل وحدة معالجة رسوميات في الشبكة تحمل حرف النموذج ورقم نسختها المكرّرة" width="900">
</p>

**📊 جديد: اختبار الأداء (benchmark) والمشاركة — أرقام حقيقية من جهازك، وتقديرات أفضل للجميع.** نزّل نموذجًا، وشغّله عبر خادم، وقِس معدل الرموز في الثانية (tok/s) الفعلي على أجهزتك — ثم ساهم بالنتائج في المشروع كطلب سحب (PR)، مباشرة من واجهة الطرفية. دون الحاجة إلى أداة `gh`، ودون حساب لدى جهة خارجية. يُحفظ كل تشغيل محليًا أولًا، وتستبدل قياساتك الخاصة التقديرات في جدول الملاءمة (fit table)، وكل مساهمة تُدمج تصدر مع الإصدار التالي: أي شخص على أجهزة مطابقة يحصل على أرقام مقاسة `✓` قبل أن يشغّل أي اختبار أداء. [اتبع دليل اختبار الأداء خطوة بخطوة ←](docs/benchmarking.md)

![عرض llmfit: البحث عن نموذج، ومحاكاة أجهزة مختلفة، وتخطيط نشر](assets/demo.gif)

## الميزات

- **الكشف التلقائي عن الأجهزة**: يكشف أنوية المعالج المركزي، وذاكرة النظام، ووحدات معالجة الرسوميات المنفصلة/المدمجة المتاحة، وذاكرة الرسوميات، ومعمارية الذاكرة الموحدة (NVIDIA CUDA، Apple Silicon، AMD ROCm، Intel OneAPI).
- **محرك توافق النماذج**: يحلل عدد معاملات النموذج، وأطوال السياق، وصيغ التكميم (GGUF، AWQ، GPTQ، EXL2) لتقدير بصمة الذاكرة وأداء الرموز في الثانية.
- **واجهة طرفية تفاعلية (TUI) ولوحة تحكم ويب**: اختر بين واجهة طرفية خفيفة بدون اعتماديات، أو لوحة تحكم ويب غنية بالميزات.
- **نقطة نهاية واجهة برمجة تطبيقات REST**: يعرض نقاط نهاية JSON قياسية عبر HTTP (`/api/v1/system`، `/api/v1/models`) للتكامل مع منسّقي العمل، ولوحات التحكم، وخطوط النشر الآلية.
- **دعم متعدد المنصات**: macOS (Apple Silicon و Intel)، Linux (x86_64 و ARM64)، و Windows (x86_64).
- **مئات النماذج ومزوّدي التشغيل. أمر واحد للعثور على ما يعمل على أجهزتك.**

أداة طرفية تختار من نماذج اللغة الكبيرة ما يناسب ذاكرة النظام والمعالج المركزي ووحدة معالجة الرسوميات في جهازك. تكتشف عتادك، وتقيّم كل نموذج من حيث الجودة والسرعة والملاءمة وطول السياق، وتخبرك بالنماذج التي ستعمل فعلًا بشكل جيد على جهازك.

يأتي بواجهة طرفية تفاعلية (TUI) افتراضيًا، وبوضع سطر أوامر (CLI) تقليدي. يدعم الأجهزة متعددة وحدات معالجة الرسوميات، ومعماريات MoE، والاختيار الديناميكي للتكميم، وتقدير السرعة، ومزوّدي التشغيل المحليين (runtime providers)، مثل Ollama و llama.cpp و MLX و Docker Model Runner و LM Studio.

---

## المشاريع الشقيقة

- [narsil](https://github.com/AlexsJones/narsil) — محرك جلسات وكلاء يحافظ على عمل وكلائك عبر الأعطال، وإعادة التشغيل، وإغلاق نوافذ الطرفية، على أي نموذج.
- [sympozium](https://github.com/sympozium-ai/sympozium/) — إدارة الوكلاء في Kubernetes.
- [llmserve](https://github.com/AlexsJones/llmserve) — واجهة طرفية بسيطة لخدمة نماذج اللغة الكبيرة المحلية. اختر نموذجًا، واختر واجهة خلفية (backend)، وشغّله عبر خادم.
- [llama-panel](https://github.com/AlexsJones/llama-panel) — تطبيق أصلي لـ macOS لإدارة مثيلات llama-server المحلية.

---

## التوثيق

|  |  |
|---|---|
| **البدء** | [التثبيت](#التثبيت) · [الاستخدام](#الاستخدام) · [آلية العمل](#آلية-العمل) |
| **الأدلة** | [دليل TUI](docs/tui.md) · [اختبار الأداء خطوة بخطوة](docs/benchmarking.md) · [CLI والأتمتة](docs/cli.md) · [وضع العنقود](docs/cluster.md) · [مزوّدو التشغيل](docs/providers.md) · [تكامل OpenClaw](docs/openclaw.md) |
| **المرجع** | [آلية العمل بالتفصيل](docs/how-it-works.md) · [دعم المنصات ووحدات معالجة الرسوميات](docs/platform-support.md) · [مواصفة مخرجات JSON](docs/json-output.md) · [نماذج مخصصة](docs/custom-models.md) · [التطوير](docs/development.md) |
| **المشروع** | [المساهمة](#المساهمة) · [البدائل](#البدائل) · [توقيع الكود](#توقيع-الكود) · [الترخيص](#الترخيص) |

---

## التثبيت

### Windows

#### WinGet

</div>

```sh
winget install --exact --id AlexsJones.llmfit
```

<div dir="rtl">

#### Scoop

</div>

```sh
scoop install llmfit
```

<div dir="rtl">

إذا لم يكن Scoop مثبّتًا، اتبع [دليل تثبيت Scoop](https://scoop.sh/).

### macOS / Linux

#### Homebrew

ملف تنفيذي مُجهّز مسبقًا (يُوصى به، يعمل على جميع إصدارات macOS/Linux):

</div>

```sh
brew install AlexsJones/llmfit/llmfit
```

<div dir="rtl">

أو من صيغة homebrew-core، التي تبني من المصدر على إصدارات macOS التي لا تتوفر لها حزمة جاهزة (bottle):

</div>

```sh
brew install llmfit
```

<div dir="rtl">

#### MacPorts

</div>

```sh
port install llmfit
```

<div dir="rtl">

#### تثبيت سريع

</div>

```sh
curl -fsSL https://llmfit.axjns.dev/install.sh | sh
```

<div dir="rtl">

يُنزّل أحدث ملف تنفيذي من GitHub ويثبّته في `/usr/local/bin` (أو `~/.local/bin` إذا لم يكن sudo متاحًا).

**التثبيت في `~/.local/bin` دون sudo:**

</div>

```sh
curl -fsSL https://llmfit.axjns.dev/install.sh | sh -s -- --local
```

<div dir="rtl">

### uv / pip
لتثبيت llmfit أو تحديثه:

</div>

```sh
uv tool install -U llmfit
```

<div dir="rtl">

للتشغيل دون تثبيت:

</div>

```sh
uvx llmfit
```

<div dir="rtl">

يمكنك أيضًا تثبيت llmfit كحزمة Python بالطريقة المعتادة باستخدام أدوات مثل pip أو uv.

### الملفات التنفيذية المُجهّزة مسبقًا

نزّل الملفات التنفيذية الجاهزة لأنظمة Linux و macOS و Windows مباشرةً من صفحة [GitHub Releases](https://github.com/AlexsJones/llmfit/releases). لا تُنشر الملفات التنفيذية لنظام Windows إلا بعد أن تُوقِّعها مهمة `sign-windows` الخاصة بذلك الإصدار، وتعيد تحزيمها، وتعيد حساب قيم التحقق (checksums) لها؛ وإذا تم تخطّي التوقيع أو فشل، تُحجب أصول Windows ثم تُرفق عند إعادة تشغيل سير عمل الإصدار (بعد الموافقة على طلبات التوقيع الجديدة) بدلًا من نشرها دون توقيع. لم تكن الإصدارات السابقة لـ v1.1.19 تتضمّن هذه الحماية، لذا تحقّق من توقيع الملف التنفيذي في الإصدارات الأقدم إذا كنت تحتاج إلى ملف تنفيذي موقّع.

---

## النشر عبر الحاويات

يوفّر `llmfit` صورة Docker متعددة المعماريات (`ghcr.io/alexsjones/llmfit`) تدعم الوضع التفاعلي (CLI/TUI) ووضع خادم واجهة الويب / API الذي يعمل دون واجهة (headless).

### واجهة الطرفية التفاعلية (TUI)

لإطلاق واجهة الطرفية التفاعلية (TUI) بدلًا من ذلك، مرّر الخيار العام `--tui`:

</div>

```sh
docker run -it --rm ghcr.io/alexsjones/llmfit --tui
```

<div dir="rtl">

### غير تفاعلي

يطبع هذا الأمر JSON من أمر `llmfit recommend`.

</div>

```sh
docker run ghcr.io/alexsjones/llmfit
```

<div dir="rtl">

يطبع هذا الأمر JSON من أمر `llmfit recommend`. ويمكن الاستعلام عن هذا الـ JSON لاحقًا باستخدام `jq`.

</div>

```
podman run ghcr.io/alexsjones/llmfit recommend --use-case coding | jq '.models[].name'
```

<div dir="rtl">

لإطلاق واجهة الطرفية التفاعلية (TUI) بدلًا من ذلك، مرّر الخيار العام `--tui`:

</div>

```sh
docker run --rm -it ghcr.io/alexsjones/llmfit --tui
```

<div dir="rtl">

### من المصدر

</div>

```sh
git clone https://github.com/AlexsJones/llmfit.git
cd llmfit
cargo build --release
# الملف التنفيذي موجود في target/release/llmfit
```

<div dir="rtl">

---

## الاستخدام

### واجهة الطرفية (TUI)

شغّل `llmfit` في طرفيتك دون أي خيارات لبدء المتصفح التفاعلي:

</div>

```sh
llmfit          # واجهة طرفية تفاعلية: عتادك، كل نموذج، مرتبة
```

<div dir="rtl">

تعرض واجهة الطرفية مواصفاتك المكتشفة في الأعلى، وكل نموذج مُقيَّم من حيث الملاءمة، والسرعة، والجودة، وطول السياق. راجع [دليل واجهة الطرفية](docs/tui.md) للتنقل، والتخطيط، والمحاكاة، والتنزيلات، ولوحة المتصدرين المجتمعية، واختبارات الأداء (benchmarks).

اختصارات المفاتيح داخل واجهة الطرفية:
- الضغط على `b` لفتح اختبارات الأداء المجتمعية، والضغط على `I` لفتح اختبارات أداء الاستدلال المباشر
- الضغط على `h` لعرض المساعدة واختصارات المفاتيح
- التنقل بين عناصر القائمة بالمفاتيح `↑` / `↓` أو `k` / `j`
- الضغط على `/` لتصفية النماذج حسب الاسم، أو العائلة، أو التكميم (quantization)
- الضغط على `Esc` لمسح البحث أو الرجوع

### خيارات سطر الأوامر

</div>

```sh
# طباعة بيانات العتاد والنماذج الموصى بها إلى المخرج القياسي
llmfit recommend

# إخراج ملف تعريف النظام والتوصيات بصيغة JSON خام
llmfit recommend --json

# تقدير سعة SSD لإبقاء ثلاثة نماذج قابلة للتشغيل
llmfit storage --keep 3 --selection largest --json

# بدء خادم HTTP API المدمج
llmfit serve --host 0.0.0.0 --port 8787
```

<div dir="rtl">

راجع [تخزين مكتبة النماذج](docs/cli.md#model-library-storage) للاختيار،
وحجز نظام التشغيل، ومساحة التنزيل المؤقتة، وهامش المساحة الحرة، ومحاكاة العتاد.

### واجهة الويب وخادم API

</div>

```sh
docker run -d -p 8787:8787 ghcr.io/alexsjones/llmfit serve
```

<div dir="rtl">

#### Docker Compose

</div>

```yaml
---
services:
  llmfit:
    image: ghcr.io/alexsjones/llmfit:latest
    container_name: llmfit
    restart: unless-stopped
    command: ["serve", "--host", "0.0.0.0", "--port", "8787"]
    ports:
      - "8787:8787"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8787/health"]
      interval: 15s
      timeout: 5s
      retries: 3
      start_period: 10s
```

<div dir="rtl">

للبرامج النصية، والوكلاء، والمخرجات التقليدية للطرفية:

</div>

```sh
llmfit fit                    # جدول بكل النماذج مرتبة حسب الملاءمة
llmfit fit --show-incompatible # عرض النماذج غير المتوافقة مع الخلفية كغير قابلة للتشغيل أيضًا
llmfit recommend --json       # أفضل الخيارات بصيغة JSON (لاستهلاك الوكلاء/البرامج النصية)
llmfit info "<model>"         # نموذج واحد: تحليل الملاءمة، أساس التقدير، أوامر التحقق
llmfit bench                  # قياس tok/s وتقييم الموجّه (prompt eval) في Ollama على مزوّد التشغيل العامل لديك
llmfit doctor                 # تقرير اكتشاف العتاد لتقارير الأخطاء
llmfit serve                  # بدء واجهة برمجة التطبيقات وواجهة المستخدم عبر الويب
```

<div dir="rtl">

المرجع الكامل: [CLI والأتمتة](docs/cli.md).

### وضع العنقود

تحقق مما يناسب عدة أجهزة قبل بدء تشغيل vLLM عليها. يقرأ llmfit عنقود Kubernetes، أو لوحة تحكم Ray، أو ملف `cluster.toml` مكتوبًا يدويًا، ولا يشغّل أو يجدول أي شيء أبدًا. حاليًا يخطّط بوحدات معالجة رسوميات كاملة فقط: لا وحدات جزئية (MIG، تقسيم الوقت، MPS)، ولا نموذجين على وحدة واحدة.

</div>

```sh
llmfit cluster init --kubernetes     # أو --ray-url http://<head>:8265
llmfit cluster plan GLM-5.3
```

<div dir="rtl">

راجع [دليل العنقود](docs/cluster.md) للإرشادات التفصيلية، وتوزيع النسخ المكرّرة، والحدود الحالية.

---

## المجتمع واختبارات الأداء

يتضمّن `llmfit` اكتشاف العتاد واختبارات أداء ساهم بها المجتمع. يمكنك مشاركة نتائج اختبار الأداء على عتادك باستخدام:

</div>

```sh
llmfit bench --share
```

<div dir="rtl">

---

## آلية العمل

يكتشف llmfit أجهزتك: الذاكرة (RAM)، والمعالج (CPU)، ووحدات الرسوميات (GPU/VRAM)، والواجهة الخلفية (backend)، ثم يمنح كل نموذج في كتالوجه نقاطًا عبر أربعة أبعاد: ملاءمة الذاكرة، السرعة المقدّرة، الجودة، والسياق. تأتي تقديرات السرعة من نموذج يعتمد على عرض نطاق الذاكرة (memory-bandwidth model) يستند إلى أخذ عينات من وقت التشغيل (runtime sampling) وقياسات حقيقية من المجتمع — وكل تقدير يأتي مع مدخلاته، لذا يُظهر الأمر `llmfit info` بالضبط ما يفترضه الرقم وكيفية التحقق منه على جهازك.

التفاصيل الكاملة، بما في ذلك صيغ التقدير وقاعدة بيانات النماذج: [آلية عمل llmfit](docs/how-it-works.md).

---

## المساهمة

المساهمات مرحّب بها، خاصة النماذج الجديدة.

### قبل تقديم طلب سحب (PR)

يرجى تشغيل `cargo fmt` قبل رفع (push) تغييراتك. معظم حالات فشل فحوص CI سببها كود غير منسّق:

</div>

```sh
cargo fmt
```

<div dir="rtl">

لإضافة نماذج — محليًا (بدون إعادة بناء) أو إلى الكتالوج المدمج: [نماذج مخصّصة](docs/custom-models.md).

---

## البدائل

إذا كنت تبحث عن نهج مختلف، راجع [llm-checker](https://github.com/Pavelevich/llm-checker) -- أداة CLI بلغة Node.js مع تكامل مع Ollama يمكنها سحب النماذج واختبار أدائها مباشرة. تتّبع نهجًا عمليًا أكثر من خلال تشغيل النماذج فعليًا على أجهزتك عبر Ollama، بدلًا من التقدير من المواصفات. مناسبة إذا كان لديك Ollama مثبّتًا بالفعل وتريد اختبار الأداء في العالم الحقيقي. لاحظ أنها لا تدعم معماريات MoE (Mixture-of-Experts) — تُعامل جميع النماذج كنماذج كثيفة (dense)، لذا ستعكس تقديرات الذاكرة لنماذج مثل Mixtral أو DeepSeek-V3 العدد الإجمالي للمعاملات بدلًا من الجزء النشط الأصغر.

---

## توقيع الكود

يُراد أن تكون الملفات التنفيذية (binaries) لإصدارات llmfit على Windows موقّعة رقميًا (Authenticode) عبر [SignPath.io](https://about.signpath.io/)، مع شهادة توقيع كود مجانية تقدّمها [مؤسسة SignPath](https://signpath.org/). لا يرفق سير عمل الإصدار (release workflow) أصول Windows إلا بعد أن تُوقِّعها مهمة `sign-windows`، وتعيد تحزيمها، وتعيد حساب قيم التحقق لها؛ عند تخطّي التوقيع أو فشله، تُحجز ملفات zip لنظام Windows (ومعها حزم wheel الخاصة بـ Windows على PyPI المبنية منها) حتى يُعاد تشغيل سير العمل على الوسم (tag) وتتم الموافقة على طلبات التوقيع الجديدة التي تقدّمها إعادة التشغيل تلك. قد تنشر الإصدارات السابقة لـ v1.1.19 ملفًا غير موقّع (artifact) لنظام Windows، لذا تحقّق من توقيع الملف التنفيذي في تلك الإصدارات قبل الاعتماد عليه.

يحدث التوقيع تلقائيًا في [خط أنابيب الإصدار](.github/workflows/release.yml): لا يُقدَّم للتوقيع إلا الملفات التي يبنيها GitHub Actions من هذا المستودع، ويوافق على طلبات التوقيع مشرفُ المشروع ([@AlexsJones](https://github.com/AlexsJones)).

**سياسة توقيع الكود:** راجع [سياسة وشروط توقيع الكود لمؤسسة SignPath](https://signpath.org/terms).

**الخصوصية:** لن ينقل هذا البرنامج أي معلومات إلى أنظمة شبكية أخرى إلا إذا طُلب ذلك صراحةً من قِبل المستخدم أو الشخص الذي يثبّته أو يشغّله. يتواصل llmfit مع الخدمات الخارجية فقط عند استخدامك الصريح للميزة المقابلة (مثل تنزيل النماذج، أو استعلامات مزوّدي التشغيل (runtime providers)، أو لوحة المتصدّرين المجتمعية).

---

## الترخيص

MIT

</div>
