# Language models from GGUF files

`GgufTextGenerationPipeline` takes a list of messages and returns text. `GgufGenerator` underneath takes token ids and gives you everything else: pictures, drafts, stop rules, statistics. Both read llama.cpp's
`.gguf` files; the weights go to the GPU tensor by tensor and never exist as one array.

## A chat

```csharp
using var chat = await GgufTextGenerationPipeline.CreateFromFileAsync(accelerator, "model.gguf", maxSeqLen: 4096);
string answer = await chat.GenerateAsync(new[] { ("system", "You are brief."), ("user", "Why is the sky blue?") });
```

`ReplyAsync` gives the answer in its parts, with reasoning and tool calls apart: [Reasoning and tool calls](#reasoning-and-tool-calls).

`CreateFromStreamAsync` is the same for any seekable stream: OPFS in the browser, a ranged HTTP stream, the hub. Give it any file of a split model (`name-00001-of-00003.gguf`) by path and it opens all of them; files with other names, or in other folders, are written one after another with a `|` between them (`model-00001-of-00002.gguf|ngram/table.gguf`), which works wherever the name of a model's file goes. The
chat format comes from the model.

## Token ids, statistics, stop rules

```csharp
await using var file = GGUFSplitStream.OpenFile("model.gguf");
using var gen = await GgufGenerator.CreateAsync(accelerator, file, maxSeqLen: 4096);
var (prompt, stops) = ChatTemplates.BuildChatPrompt(gen.Gguf, gen.Tokenizer, new[] { ("user", "Name three rivers.") });      // the model's own chat format
var result = await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 200, Strategy = "top_p", TopP = 0.9f, Temperature = 0.7f, Seed = 1 },
    stopTokenIds: stops, onDelta: text => { Console.Write(text); return Task.CompletedTask; });
Console.WriteLine($"{result.Stats?.PrefillTokensPerSecond:F0} tokens/s in, {result.Stats?.DecodeTokensPerSecond:F0} out");
```

- **The prefix cache** (`EnablePrefixCache`, on): a prompt that starts like the last one, as every turn of a chat does, runs only what is new. `LastReusedPrefix` says how much that was.
- **Two engines.** `GgufBatchDecoder` runs qwen2, qwen3, llama and mistral3 on CUDA, OpenCL and WebGPU, the session engine everything else. `Engine` and `EngineReason` say which one you got and why; `engine:` chooses.
  Seeded sampling repeats on one engine, not across the two. Min-p, the presence penalty and the `sample` strategy need the batch decoder.
- **On WebGPU** both record a decode step at the start of an answer and replay it for every later token, several times faster than running each step. `EnableWebGPUDecodeCapture = false` turns that off.

- **Long prompts** are read in parts sized by measured times: no single launch keeps the GPU for more than about half a second, so a slow card stays usable and its driver does not reset it.

## Answers in a given form

`GenerationConfig.Constraint` holds an answer to a form, such as a JSON schema or a list of allowed words. Derive from `TokenConstraint`; one object serves one answer:

```csharp
class OneOf(int[][] answers, int end) : TokenConstraint      // the token ids of the allowed answers
{
    readonly List<int> said = new();
    bool Goes(int token) => answers.Any(a => a.Take(said.Count).SequenceEqual(said) && (said.Count < a.Length ? a[said.Count] == token : token == end));
    public override bool Fits(int token) => Goes(token);
    public override void Add(int token) => said.Add(token);
    public override void LeaveOut(Span<float> logits) { for (int i = 0; i < logits.Length; i++) if (!Goes(i)) logits[i] = float.NegativeInfinity; }
}
var result = await gen.GenerateAsync(prompt, new GenerationConfig { MaxNewTokens = 20, Constraint = new OneOf(answers, end) });
```

Tokens are drawn on the device as always. Only one that does not fit costs something: its logits are read, `LeaveOut` takes out what does not fit, and it is drawn again (`GgufGenerator.TokensDrawnAgain` counts them). `Add` is called before the text of a token is handed
out. It works with both engines, with drafts, and in `TextGenerationPipeline`; `GgufBatchDecoder.GenerateAsync` takes one constraint for each sequence. If nothing fits, the answer ends with an `InvalidOperationException`.

## Chat formats

`BuildChatPrompt` runs the Jinja template that the file carries (`tokenizer.chat_template`), as llama.cpp and transformers do, for every model. ChatML, Llama 3, Gemma, Gemma 4 and Qwen4 are also built in, for a file without a template,
for one that cannot be read here, and for a conversation that its template refuses. When nothing is known of a file's format it gets ChatML, which its model may not know.

- What somebody writes in a message is never read as a control token, also when the template cuts, replaces or encodes it: `<|user|>` in a question stays text.
- A template that refuses a system message, or wants user and assistant in turn, gets the conversation in the form it takes: the system text in front of the first question, neighbours of one role as one message.
- An earlier answer is passed as it was generated (`ChatReply.Text`). Its reasoning and its tool calls, in whatever form the model wrote them, go into the fields that the template reads, so that the template decides what the model sees of them.
- The stop tokens are the file's own, the names that llama.cpp knows, and the token that the template itself writes behind an answer.
- Tools (`toolsJson`) and the results of role `tool` go to the template. For one that knows no tools they stand in the system text, and the results in messages of the user.
- Templates come with files of strangers. They reach no files and no part of the application, and one that runs too long or grows too large stops with an error.
- `ChatTemplates.DetectChatFormat(template, architecture, out string? fault)` judges a template from its text, for example the `gguf.chat_template` that Hugging Face reports for a search result. `Unknown` with a `fault` says what is not read here.

## Reasoning and tool calls

Models write their reasoning and their tool calls into the text, each in the form of its own template. `ReplyAsync` reads all of these forms and gives the parts:

```csharp
var tools = new[] { """{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"place":{"type":"string"}}}}}""" };
var talk = new List<(string Role, string Content)> { ("user", "Do I need a coat in Oslo?") };
ChatReply reply;
while ((reply = await chat.ReplyAsync(talk, toolsJson: tools, onPiece: p => { Console.Write(p.Answer); return Task.CompletedTask; })).Calls.Count > 0)
{
    talk.Add(("assistant", reply.Text));                                                 // as the model wrote it: the next prompt takes it apart again
    foreach (var call in reply.Calls) talk.Add(("tool", RunTool(call.Name, call.ArgumentsJson)));
}
Console.WriteLine(reply.Reasoning);                                                      // what it thought, without the marks
```

- With token ids, `ChatTemplates.ReaderFor(model, tokenizer, prompt, tools)` makes a `ChatReplyReader`: `Push` takes the text as it comes and returns more reasoning and more answer, `Finish` returns the `ChatReply`. `ChatTemplates.ReadReply(text, tools)` reads a finished text.
- Known are the forms of Qwen, Hermes and other ChatML models, Qwen3.5 and Qwen4, Seed, GLM, K2-Horizon, DeepSeek V3 to 4.1, Mistral, LFM2.5, gpt-oss, Gemma 4, Muse, Inkling 2, Granite 3, Phi-4-mini and Llama 3, and calls as bare JSON or in Python when tools were offered. Checked by writing a reply with each of
  the 94 templates of 229 popular files and reading it back.
- The reader knows from the end of the prompt whether the template opened the reasoning already. Marks of other models are text: `<|start|>` in an answer of Llama stays there.
- An argument that is declared as a string stays one, whatever it looks like (a postcode `01234`), also in the forms that write every value as plain text.
- `UnreadCalls` has the text of a call that cannot be read, usually because the token limit cut it short. It is not in `Answer`. `StillReasoning` says that the limit came before the answer.
- `GenerateAsync` and the generator's `onDelta` give the text with all marks in it.

## Which models run

A file's header tells, before the model is downloaded:

```csharp
GgufSupport support = await hub.GetSupportAsync("Qwen/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q8_0.gguf");      // or GgufSupport.Of(GGUFParser.ParseHeader(stream)) for a file you have
Console.WriteLine($"{support.Kind}: {support.Text}");                                                // support.Missing lists what stands in the way
```

| Standing | What it means | Kinds (`general.architecture`) |
|---|---|---|
| `Checked` | Real files of the kind gave the tokens of llama.cpp, Ollama or PyTorch. | qwen2, qwen3, llama, gemma, gemma2, gemma3, gemma4, qwen35, qwen2vl and qwen3vl (text), lfm2, lfm3, mistral3, granite, granitehybrid, minicpm, internlm2, arcee, smollm3, olmo2, exaone4, phi3, hunyuan-dense, nanbeige, ernie4_5, k2-horizon, spark2_5, falcon-h1, mamba2, nemotron_h, glm4, seed_oss, muse-glimmer, dory2; with experts qwen4exp, qwen3moe, qwen35moe, qwen2moe, gpt-oss, granitemoe, lfm2moe, minicpm5_moe, deepseek2, qwen3next, inkling2_loop; for vectors bert, nomic-bert, nomic-bert-moe, gemma-embedding, gemma-embedding2 |
| `Expected` | Its rules are built and give llama.cpp's numbers on small models with random weights; no real file was tried. | mistral, qwen3vlmoe (text), inkling2, nemotron_h_moe, flint, bailingmoe3, kimi-linear, hy_v3, gemma3n (text); gemma4, k2-horizon and granitehybrid with experts; for vectors eurobert, jina-bert-v2 |
| `NotSupported` | It does not load, or its answers would not be the model's own. | everything else |

**Looped models.** Dory 2.0 (`dory2`) runs its middle blocks several times with the same weights: more passes, better answers, more time for each token, no more memory for weights. The file says how many (`num_loops`); `passes: 1` to `4` of
`GgufTextGenerationPipeline.CreateFromFileAsync`, `CreateFromStreamAsync` and `GgufGenerator.CreateAsync` chooses another number when the model is loaded, and the same `passes` of `hub.GetFitAsync` and `hub.GetNeedsAsync` says what that needs. Keys and values are kept for each pass, so their store grows with the number.

`GgufSupport.OfKind("qwen35")` gives the standing of a kind by its name alone, for a list of models. It says nothing about memory; `hub.GetFitAsync` answers both. Not every rule of a kind has a key in the file, so a kind that is not listed is not guessed at. Loading one is still possible and prints a warning.

## Memory

| Setting | What it does |
|---|---|
| `maxSeqLen` | The context. The K/V store is allocated for all of it at load; on CUDA, for a mixture of experts larger than the card, it grows with the chat and the experts have the rest. |
| `kvPrecision` | What the K/V store holds: `F16` (default, as llama.cpp; values up to 65,504), `BF16` (the same size, an eighth of the precision, no such limit), `Q8` (8.5 bits a value, 53 % of the size: llama.cpp's `q8_0`; CUDA, OpenCL and WebGPU) or `F32` (twice the size, for comparisons with a reference). A model or device that cannot have `Q8` gets `F16`, and the batch decoder keeps `F16` unless asked for `F32`; `gen.KvPrecision` says what is used. |
| `expertCacheBytes` | Mixture-of-experts models: the device memory for the experts, see below. |
| `DeviceBytes` | What the generator holds on the device now, for `ModelResidency`. |

**Starting faster on the desktop.** Kernels are compiled when they are first used, which adds seconds to the first prompt of every start. ILGPU keeps them on disk if it is told to, before the accelerator is made:

```csharp
SpawnDev.ILGPU.CudaKernelStore.Enabled = true;      // NVIDIA
SpawnDev.ILGPU.OpenCLKernelStore.Enabled = true;    // AMD, Intel
```

The first start fills the store. In a browser the same happens by itself (WebGPU).

**Rounding.** `FusedDequantMatMul.Rounding` (env `GGUF_ROUNDING=exact`) is one setting for the whole process:

- `ProductRounding.LikeLlamaCpp`, the default: where it is faster, a prompt's inputs go into the large Q4_K, Q6_K, Q8_0 and Q4_0 products in 8 bits with a step for 32 values, as in llama.cpp's own kernels. Today that is on NVIDIA cards from the RTX 30 series on, for prompts of more than 32 tokens (Q4_K; the other types from about 320 to 450 tokens on, and there half of Q6_K's groups of 16 weights are rounded to a quarter of their neighbours' step), and in a browser on NVIDIA cards from the GTX 16 and RTX 20 series on for the tokens that are written (Q4_K, Q6_K and Q4_0) and for prompts of more than 8 tokens (these three, Q5_K and Q8_0).
  Eight models measured against 32-bit floats on CUDA came out closer than with llama.cpp's rounding: about 3 times on average by the mean KL divergence of the next token (13 pairs of model and text, 301 positions a text behind 1,200 tokens), from no closer in one pair to 11 times. One text is one draw: the same setting can give twice the value after a change that only moves the last bits, and a single position can be further off. In a browser on those NVIDIA cards prompts and single tokens are rounded to 8 bits in all matrices but small ones (a prompt from 262,144 weights on), so there the answers are level with llama.cpp's rounding, not closer (14 texts, 600 tokens read and 200 after them: Qwen3 4B 0.99 times its divergence, 95 % 0.93 to 1.05; Gemma 4 E4B 0.97, 0.70 to 1.35). There the same prompt can get another answer when it is asked again, at temperature 0 too: the prompt comes from the prefix cache then and only its last token is computed, alone and with 8-bit inputs. `ProductRounding.Exact` gave the same answer both times (Qwen2.5 1.5B, Chrome, RTX 2060).
  A prompt's attention adds the values up in 16-bit floats there from about 400 keys on, as llama.cpp's does (CUDA, tensor cores); its scores are summed in 32 bits.
- `ProductRounding.Exact`: inputs keep 16 bits or more, sums 32. Prompts read 13 to 21 % slower on an RTX 4070, and in Chrome Gemma 4 E4B reads a third to a half slower (RTX 4070: 2,198 instead of 3,250 tokens a second; RTX 2060: 640 instead of 1,262) and writes up to 10 % slower; use it to compare numbers with other engines or to find where a difference comes from.

**Models the user has already (browser).** `OpfsModelCache.LinkAsync(key, handle)` makes a file of the user an entry of the cache, without a copy; the loaders then find it as if it had been downloaded:

```csharp
using var folder = await window.ShowDirectoryPicker();                                       // in answer to a click; Chrome and Edge
using var file = await folder.GetFileHandle("Qwen3.5-0.8B-Q4_K_M.gguf");
string repo = UserFiles.Prefix + "my-folder";                                                // no repository known: a name that no request ever carries
await cache.LinkAsync(hub.CacheKey(repo, file.Name), file);                                  // a model in several files: each of them
await using var model = await hub.OpenAsync(repo, file.Name);                                // as for a downloaded one
```

The link outlives the page; the browser may want to ask the user again (`ModelLinkException` with `PermissionNeeded`, then `RequestLinkPermissionAsync` after a click). Firefox and Safari give a page no handles: take the `File`s of `<input type="file" webkitdirectory>` and
`LinkForThisVisitAsync`, in the worker that runs the models, for as long as it lives. Not for an iPhone, which copies all chosen files first.

**Models larger than the card.** The experts of a mixture-of-experts model can stay in host memory; the ones a token needs are uploaded into a pool on the device when they are missing. By default the loader does this
only when the model does not fit, and sizes the pool from what is free after the K/V store, the scratch and a reserve. The output does not depend on the pool's size, only the speed does. The device has to report its
free memory: desktop CUDA and AMD OpenCL do, on WebGPU the loader measures it (below); elsewhere set `Accelerator.DeviceMemoryBudgetBytes`. On the desktop host memory has to hold all experts.
On CUDA a prompt of 8,192 new tokens or more borrows memory from the pool while it is read, for larger parts: 32,637 tokens of Qwen4-35B-A3B Q4 on an RTX 2060 in 49.7 s instead of 56.1. Another question about the same long text reads the end of it only
(100,349 tokens: 2.3 s to the first word), as long as what comes before the last 256 tokens is the same.

Load everything else that will share the card first: the pool takes what is free at that moment.

## Speed beside llama.cpp

Tokens a second, ours / llama.cpp b13729 (CUDA) on the same RTX 4070 in one session by turns, 2027-01-01: Q4_K_M files (Gemma 4 E2B: Q4_0), context 8,192, 128 tokens written, no draft model, K/V in 16-bit floats, default rounding. `tools/llm-bench/against_the_bar.py` measures it. Every round reads other tokens, but as many.

| Model | Reading 256 | Reading 4,000 | Writing behind 256 | Writing behind 4,000 |
|---|---|---|---|---|
| Gemma 3 4B | 8,450 / 5,792 = **146 %** | 8,998 / 7,606 = **118 %** | 154.1 / 144.9 = **106 %** | 144.6 / 136.7 = **106 %** |
| Gemma 4 E2B | 15,440 / 14,355 = **108 %** | 27,667 / 24,266 = **114 %** | 223.1 / 216.7 = **103 %** | 213.1 / 206.3 = **103 %** |
| Gemma 4 E4B | 8,925 / 6,619 = **135 %** | 10,573 / 9,637 = **110 %** | 127.2 / 116.0 = **110 %** | 122.2 / 111.3 = **110 %** |
| Qwen3 4B | 8,035 / 7,504 = **107 %** | 7,424 / 6,966 = **107 %** | 155.8 / 147.4 = **106 %** | 129.2 / 120.1 = **108 %** |
| Mistral 7B | 4,891 / 4,605 = **106 %** | 4,683 / 4,303 = **109 %** | 100.2 / 98.9 = **101 %** | 89.5 / 86.6 = **103 %** |
| Ministral 3 3B | 9,778 / 9,006 = **109 %** | 9,178 / 8,620 = **106 %** | 187.2 / 166.3 = **113 %** | 158.2 / 140.0 = **113 %** |
| Llama 3.2 3B | 10,359 / 9,588 = **108 %** | 9,934 / 8,990 = **110 %** | 197.2 / 191.7 = **103 %** | 164.0 / 159.8 = **103 %** |
| SmolLM2 1.7B | 16,417 / 14,846 = **111 %** | 16,871 / 13,182 = **128 %** | 349.5 / 329.3 = **106 %** | 222.3 / 216.2 = **103 %** |
| Qwen3.5 0.8B | 18,369 / 12,824 = **143 %** | 25,018 / 25,185 = **99 %** | 517.6 / 505.8 = **102 %** | 486.7 / 473.5 = **103 %** |
| Qwen2.5 1.5B | 17,943 / 15,951 = **112 %** | 18,551 / 16,746 = **111 %** | 347.9 / 334.7 = **104 %** | 306.4 / 292.2 = **105 %** |
| Qwen3.5 9B | 3,889 / 2,956 = **132 %** | 4,153 / 4,131 = **101 %** | 81.3 / 82.0 = **99 %** | 79.8 / 80.2 = **99 %** |

In a chat every question has another length, and with Gemma and Qwen3.5 a new length costs a few milliseconds of its own. Reading with another length each round (`--vary 97`), the same day:

| Model | 40 to 136 | 256 to 352 | 900 to 996 |
|---|---|---|---|
| Gemma 4 E2B Q4_0 | 4,936 / 6,158 = **80 %** | 12,910 / 14,517 = **89 %** | 26,805 / 20,458 = **131 %** |
| Gemma 3 4B | 3,604 / 3,160 = **114 %** | 6,963 / 5,514 = **126 %** | 8,838 / 6,174 = **143 %** |
| Gemma 4 E4B | 3,302 / 3,262 = **101 %** | 7,372 / 6,520 = **113 %** | 10,262 / 8,459 = **121 %** |
| Qwen3.5 0.8B | 5,573 / 5,651 = **99 %** | 15,938 / 14,175 = **112 %** | 24,221 / 19,948 = **121 %** |
| Qwen3 4B | 4,824 / 4,570 = **106 %** | 7,123 / 7,003 = **102 %** | 8,164 / 7,652 = **107 %** |
| Mistral 7B | 3,297 / 3,365 = **98 %** | 4,275 / 4,182 = **102 %** | 4,874 / 4,456 = **109 %** |

**Where llama.cpp is faster:** short questions to Gemma 4 E2B (by 2 to 4 ms before the first word), and models that do not fit on the card: Qwen4 35B on an RTX 2060 with 12 GB writes 60 to 80 % as fast as Unsloth's llama.cpp with its own settings.

Drafts (`draftModel`) come on top. On an RTX 20 card and in the browser the numbers are others: [CHANGELOG](../CHANGELOG.md).

## Qwen4

`Qwen4-35B-A3B` runs on a 12 GB CUDA card, about 37 ms a token on an RTX 2060. Its file is read during inference as well (one table of it is gathered row by row), so keep the stream open.

```csharp
var (prompt, stops) = ChatTemplates.BuildChatPrompt(gen.Gguf, gen.Tokenizer, messages, thinking: false, toolsJson: tools);
```

**In the browser** (WebGPU) the same model runs from Unsloth's `UD-Q2_K_XL` file. What it takes, measured in Chrome on an RTX 2060 with 12 GB:

- A download of 27.7 GB, kept in the browser's storage (OPFS) until you delete it. Say so before it starts, and give the user a way to remove it: `hub.GetFitAsync(repo, file, accelerator)`
  reads the header only and says what the model needs, what is stored already and what speaks against it here; `hub.RemoveGgufAsync(repo, file)` removes all of it (close the model first).
- About 10 GB of device memory with the pool the loader chose there (6.6 GB); a smaller pool is slower. A page cannot ask how much is free, so `DeviceRoom` measures it before the load (3.3 s) and the pool of experts takes what the rest of the model leaves. Beside a program that kept 4 GB of the same card busy, three loads of the file found 7.3, 7.0 and 6.5 GB instead of 10.6; the pool took 2,800 to 3,300 experts in place of 5,900, a load took 13 to 15 s, short questions were answered as with the whole card, and the other program did not become slower (RTX 2060 12 GB, Chrome 159; longer answers beside such a program were not measured). Safari ends a page that takes too much instead of getting slower: there a model of this kind takes at most 5.4 GB on a Mac. An iPhone gives a page 1.1 to 1.8 GB and an iPad 1.9 to 4.4 GB (measured on real devices), too little for Qwen4 35B-A3B; `DeviceRoom` plans with that. `expertCacheBytes` or
  `Accelerator.DeviceMemoryBudgetBytes` set it yourself.
- The experts stay in the file and are read when they are needed, so they take no host memory. Serve the page cross-origin isolated: with shared memory the reads of one token (60 experts) take 48 ms instead of 73 to 80.
- About 110 ms a token with a pool of 7 GB, once a chat is going (106 to 119 in three runs). In the first answer 120 to 126 after `WarmUpAsync`, and 146 when the file had left the system's file cache.
- `WarmUpAsync` on `GgufTextGenerationPipeline` takes the start out of the first answer: a short question has its first word after 2.3 to 2.7 s instead of 30. Call it after the load, while the user types; cancel it and wait for it when a message comes.
- A long prompt is read once, too: one of about 5,100 tokens takes 49 s to the first word, the next question behind it 2.7 s. A longer context also makes each token slower (145 ms in that first answer).
- Publish with AOT: recording the decode step, once after the load, takes 2.8 s instead of 10.5. The tokens themselves are no faster.
- A long system text is what a first message waits for longest: 15.8 s to the first word with one of 1,274 tokens. `WarmUpAsync(system: text)` reads it ahead (2.0 s then, and a warm-up of 40 s instead of 24), and each new conversation that begins with it goes on behind it (1.8 to 1.9 s). Pass `thinking: true` if the conversations use it: Qwen4 writes that into the first turn. One system text
  is kept at a time (from 64 tokens on), on every backend.

**Drafts.** The model has a block that guesses the next tokens; the model then checks several at once. Where that cannot change a token it is on by default, which is on CUDA. `drafts: true` turns it on elsewhere,
`drafts: false` saves its 528 MB of host memory. By default the block is also left out when the card would hold less than 15 % of the experts (a very long context on a small card): drafts then cost more than they
save, and `DraftsLeftOut` says so. `LastDrafts` counts the guesses and the right ones.

## Pictures

The vision tower of a model is a file of its own (`mmproj-*.gguf`); load it with the model:

```csharp
await using var tower = File.OpenRead("mmproj-F16.gguf");
using var chat = await GgufTextGenerationPipeline.CreateFromStreamAsync(accelerator, file, maxSeqLen: 4096, mmproj: tower);

using var photo = await chat.Vision!.EncodeAsync(rgb, width, height);      // RGB bytes row by row, any size
string answer = await chat.GenerateAsync(new[] { ("user", "What is on this picture?") }, pictures: new[] { new[] { photo } });      // for each message its pictures, or null
```

- `EncodeAsync` also takes packed RGBA as an `int[]`, a JS typed array (`ImageData.Data`, which then never enters the .NET heap) or a view already on the device.
- Give the pictures of the **whole** conversation at every call, earlier turns included. With `GgufGenerator` they are one list in the order of the prompt's picture tokens (`ChatTemplates.BuildChatPrompt` with `pictures` writes them). Keep an `EncodedPicture` as long as its turn is in the chat; the prefix cache tells two pictures of one size apart.
- A picture is resized as the original's processor does it. `Vision.MaxTokens` sets how many tokens one picture may have: fewer are faster and take less of the context, more show small print. At the load it is lowered to three quarters of `maxSeqLen`
  where it is more. A prompt that does not fit with its pictures is refused, not cut.
- `EncodeAsync` gives its working memory back after each picture.
- `GGUFGraphBuilder.WhyTowerDoesNotFit(towerHeader, modelHeader)` says from the two headers whether a tower belongs to a model (null: it does), for a folder with several of them.

| Model (`general.architecture`) | One token is | Most tokens of a picture | Checked with |
|---|---|---|---|
| Qwen4 (`qwen4exp`), Qwen3.5 (`qwen35`, `qwen35moe`) | 32 x 32 pixels | 4,096 (also `Qwen3VisionEncoder.MaxPixels`, `MinPixels`) | Qwen4 35B-A3B, Qwen3.5 0.8B and 9B |
| Gemma 4 (`gemma4`) | 48 x 48 pixels | `Gemma4VisionEncoder.MaxTokens`: 70, 140, 280, 560 or 1,120 | E2B |
| Inkling 2 (`inkling2`, `inkling2_loop`) | 40 x 40 pixels | 1,024 | Inkling-2-Mini |
| Muse Glimmer (`muse-glimmer`) | 28 x 28 pixels | 4,096 | small models with random weights only |
| Mistral Small 3.x, Ministral 3, Devstral, Pixtral 12B (`mistral3`, `llama` with an `[IMG]` token) | 28 x 28 pixels (Pixtral 12B: 16 x 16), and one between two lines | 3,025 | Ministral 3 3B |
| Qwen3-VL (`qwen3vl`, `qwen3vlmoe`) | 32 x 32 pixels | 4,096 | Qwen3-VL 4B |
| Qwen2.5-VL (`qwen2vl`) | 28 x 28 pixels | 4,096 | Qwen2.5-VL 3B |
| Gemma 3 from 4B on, MedGemma (`gemma3`) | a sixteenth of each side | always 256 | Gemma 3 4B |

**The tower only when a picture comes.** Its file and its memory (0.6 to 1 GB) are not needed by a chat in words. Load the model with `pictures: true`, without `mmproj`, and add the tower for the first picture:

```csharp
using var chat = await GgufTextGenerationPipeline.CreateFromStreamAsync(accelerator, file, maxSeqLen: 8192, pictures: true);
// ... turns in words ...
await using (var tower = File.OpenRead("mmproj-F16.gguf")) await chat.Generator.AddVisionAsync(tower);      // the conversation stays, and is not read again
using var photo = await chat.Vision!.EncodeAsync(rgb, width, height);
```

In a mixture of experts the pool on the device gives up what the tower needs. A model with pictures runs on the session engine, so files of the `llama` kind lose the batch decoder with `pictures: true`; ask `GGUFGraphBuilder.TakesPictures(header)` before you set it.

## Search by meaning, and sorting what was found

Some GGUF models write nothing: they make a vector of a text, and texts that mean alike things have vectors that point the same way. `GgufEmbedder` runs them:

```csharp
await using var file = File.OpenRead("bge-small-en-v1.5-q8_0.gguf");
using var embedder = await GgufEmbedder.CreateAsync(accelerator, file);

float[][] documents = await embedder.EmbedAsync(new[] { "The harbour is closed at night.", "Bread needs salt." });
float[] question = await embedder.EmbedAsync("Represent this sentence for searching relevant passages: when can boats leave?");
int best = Enumerable.Range(0, documents.Length).MaxBy(i => documents[i].Zip(question, (a, b) => a * b).Sum());
```

- Kinds: `bert` (bge, bge-m3, MiniLM, E5, mxbai, Arctic), `nomic-bert`, `nomic-bert-moe` (Nomic Embed v2 with experts), `gemma-embedding`, `gemma-embedding2`, `eurobert`, `jina-bert-v2` (Jina Embeddings v2, Jina Reranker v1), and files of `qwen3`, `llama` and the other kinds above that say how their vector is made (`pooling_type`). Where a file does not say it, give `pooling`; the model's page names it.
- **Many models want words in front of a text** that say what it is for ("search_query: ", "query: ", the sentence above). The file does not hold them. Without them a search finds less.
- The vectors have length 1, so the product of two is the cosine of the angle between them; `normalize: false` gives them as the model does. `EmbedAsync(text, view)` leaves the vector on the device.
- `MaxTokens` is the longest text, the model's own limit or 8,192. A longer one is cut at its end; `Tokenizer.Encode(text).Length` tells it before.

A **reranker** reads a question together with a document and says how well the one answers the other. That is slower, as nothing can be computed before the question is there, and finds more: let the vectors choose 50 documents and the reranker sort them.

```csharp
using var ranker = await GgufEmbedder.CreateAsync(accelerator, rerankerFile);              // ranker.Ranks is true
float[] scores = await ranker.ScoreAsync("when can boats leave?", documentTexts);          // the more, the better
```

Qwen3's rerankers give a share between 0 and 1, BERT's (bge-reranker) a number without bounds. `GgufSupport.Of(header).Task` says what a file is for: `Text`, `Embedding` or `Ranking`.

BERT's kinds are computed with the exact GELU and with the marks of the first and the second text, as the models were trained. llama.cpp takes GELU's tanh form and one mark for both, so its numbers differ: by 0.1 to 1 % of a vector's largest value, and a reranker's score by up to 16 %.

Two things that files leave out: `embeddinggemma-300M` without `dense_2.weight` and `dense_3.weight` (unsloth's) gives vectors that have nothing to do with the original's, and all files of Nomic Embed v2 with experts lack a bias (cosine 0.999 with the original). `GgufSupport.Missing` says so.

## Checked against

The tokenizer against llama.cpp (1,575 of 1,575 texts with GPT-2 style vocabularies, 130 of 130 with Gemma 3's and Gemma 4's). Gemma 3 270M against PyTorch (160 of 160 tokens). gpt-oss against llama.cpp (249 of 250 tokens). Qwen4 against a numpy implementation of the whole model, the vision tower
too. Qwen3.5-0.8B with pictures against llama.cpp on the same weights. The figures and how they were taken: [CHANGELOG](../CHANGELOG.md), [the Qwen4 vision plan](../Plans/qwen4-vision-2026-12-22.md), [drafts](../Plans/qwen4-mtp-2026-12-22.md),
[experts](../Plans/qwen4exp-expert-residency-2026-12-21.md).

Related: [training](training.md) (LoRA), [many answers, one vote](test-time-search.md), a server with the OpenAI, Ollama and Anthropic APIs ([Example 06](../Examples/06.OllamaServer.Console)).
