# Evaluation Report

## 1. What we tested

We tested our RAG app on the ESP32 Series Datasheet.

We ran three experiments:

1. Which embedding model finds the right chunks best
2. Which chunk size works best
3. Which LLM gives the best answers

We also measured our two retrieval features, hybrid search and re-ranking.

Test computer:

- CPU: Intel Core i7-13700H
- RAM: 15.3 GB
- GPU: NVIDIA RTX 4060 Laptop (not used, the LLM ran on the CPU)
- Python 3.12.3, torch 2.15.0, transformers 5.24.1, sentence-transformers 6.3.0, chromadb 1.5.9

Settings for all tests: temperature 0, up to 512 new tokens, top 5 chunks given to the LLM.

## 2. Test questions

We wrote 10 questions. 8 can be answered from the datasheet and 2 cannot. Questions 7 and 8 were asked in Spanish.

1. What is the absolute maximum cumulative IO output current?
2. What is the current draw in Light-sleep mode?
3. How many GPIO pins are input-only?
4. Which strapping pins control the boot mode?
5. What are the maximum ADC sampling rates of the RTC and DIG controllers?
6. What is the maximum current of the 1.8 V internal LDO?
7. Deep-sleep current with RTC timer and memory (in Spanish)
8. Operating temperature with in-package flash or PSRAM (in Spanish)
9. What is the unit price of the ESP32-D0WD-V3? (not in the document)
10. How many GPIO pins does the ESP32-S3 have? (not in the document)

## 3. Metrics

- **Hit@3 / Hit@5:** how often the chunk with the answer is in the top 3 / top 5 results. Measured on the 8 answerable questions.
- **Accuracy:** each answer graded by hand: 1 = correct, 0.5 = partly correct, 0 = wrong.
- **Abstention:** how often the app says "I don't know" when the answer is not in the document.
- **Latency:** time to prepare the document and time per answer.

## 4. Experiment 1: Embedding models

| Embedder | Hit@3 | Hit@5 | Preparation time |
|---|---|---|---|
| bge-small-en-v1.5 | 5/8 (62.5%) | 6/8 (75%) | 35.2 s |
| all-MiniLM-L6-v2 | 5/8 (62.5%) | 5/8 (62.5%) | 11.0 s |
| paraphrase-multilingual-MiniLM | 5/8 (62.5%) | 5/8 (62.5%) | 10.8 s |

**Result:** we chose bge-small-en-v1.5. It was the only one that found 6 out of 8 answers in the top 5. It is slower, but 35 seconds once per document is fine.

## 5. Experiment 2: Chunk size

| Chunk size / overlap | Number of chunks | Hit@3 | Hit@5 | Preparation time |
|---|---|---|---|---|
| 800 / 150 | 217 | 5/8 (62.5%) | 6/8 (75%) | 34.2 s |
| 400 / 80 | 402 | 5/8 (62.5%) | 5/8 (62.5%) | 31.4 s |

**Result:** we chose 800 / 150. Smaller chunks lost one answer in the top 5. Bigger chunks keep more context, like the units and conditions next to a value.

## 6. Experiment 3: LLMs

| | Qwen3.5-0.8B | Gemma-3-1B |
|---|---|---|
| Accuracy (all 10 questions) | 6.5/10 | 5/10 |
| Accuracy (8 answerable questions) | 5.5/8 | 3/8 |
| Correct "I don't know" (2 unanswerable) | 1/2 | 2/2 |
| Wrong "I don't know" (8 answerable) | 2/8 | 4/8 |
| Time per answer | 39.6 s | 20.0 s |
| Model load time | 3.6 s | 6.0 s |

**Result:** we chose Qwen3.5-0.8B. It answered more questions correctly. Gemma was faster and better at saying "I don't know", but it also refused questions it could have answered.

### Answers and grades

| Q | Answer in top 5? | Qwen answer | Grade | Gemma answer | Grade |
|---|---|---|---|---|---|
| 1 | No | I don't know | 0 | I don't know | 0 |
| 2 | Yes | 0.8 mA | 1 | 10 µA | 0 |
| 3 | No | Says it is not given | 0 | I don't know | 0 |
| 4 | Yes | GPIO0 and GPIO2 | 1 | GPIO0 and GPIO2 | 1 |
| 5 | Yes | 200 ksps and 2 Msps (unit error) | 0.5 | I don't know | 0 |
| 6 | Yes | 40 mA | 1 | 40 mA | 1 |
| 7 | Yes | 10 µA | 1 | I don't know | 0 |
| 8 | Yes | –40 °C a 85 °C | 1 | –40 °C to 85 °C (in English) | 1 |
| 9 | Not in document | Refused | 1 | Refused | 1 |
| 10 | Not in document | 34 GPIO pins (made up) | 0 | Refused | 1 |
| | | **Total** | **6.5** | **Total** | **5** |

## 7. Hybrid search and re-ranking

These are two of our optional features. We measured them with the same 8 answerable questions, using bge-small-en-v1.5 and 800 / 150 chunks.

| Search method | Hit@3 | Hit@5 |
|---|---|---|
| Vector search only (baseline) | 5/8 (62.5%) | 6/8 (75%) |
| Hybrid search (vector + keyword) | 7/8 (87.5%) | 7/8 (87.5%) |
| Re-ranking | 6/8 (75%) | 7/8 (87.5%) |

**Result:** both features find more answers than vector search alone.

- Hybrid search gave the best result: 7 out of 8 answers in the top 3, two more than the baseline. Keyword search finds exact terms from the datasheet that vector search misses.
- Re-ranking also found 7 out of 8 in the top 5, and moved one more answer into the top 3.

Both are switched on by default in the app.

## 8. Latency

| Measure | Time |
|---|---|
| Prepare the document | 35.2 s |
| Search (one question) | 92.3 ms |
| Answer, Qwen3.5-0.8B | 39.6 s |
| Answer, Gemma-3-1B | 20.0 s |

## 9. Error analysis

**Search did not find the answer (Q1, Q3).**
The right chunk was not in the top 5, so neither model could answer. Q1 is a value inside a table, and tables lose their structure when the text is extracted. Q3 has no sentence that gives the number; you have to count the input-only pins yourself. Both models said "I don't know", which was the right thing to do with the chunks they got. With hybrid search, one of these two answers was found (section 7), so this type of error goes down when the feature is on.

**Made-up answers (Qwen Q10, Gemma Q2).**
Qwen said the ESP32-S3 has 34 GPIO pins. That chip is not in the document, so it should have said "I don't know". Gemma gave the Deep-sleep current (10 µA) for the Light-sleep question: it read the wrong row of a table.

**Refused answerable questions (Gemma Q5, Q7).**
Gemma said "I don't know" even though the answer was in its chunks. It is too careful.

**Partly correct (Qwen Q5).**
Qwen gave both sampling rates but wrote one unit wrong.

**Spanish questions.**
Qwen answered both Spanish questions correctly. Gemma answered Q8 correctly but in English.

## 10. Conclusion

- The search step is the main problem. Qwen answered 5.5 of the 6 questions where the search found the answer. Most mistakes come from tables.
- Hybrid search fixes part of this: it raised Hit@3 from 5/8 to 7/8. The LLM results in section 6 were measured before hybrid search was added, so the full app should do better than those numbers.
- The answers were slow (20–40 s) because the LLM ran on the CPU. PyTorch was installed without GPU support, so the RTX 4060 was not used.
- We only had 8 answerable questions, so one question changes a result by 12.5%. The differences between options are small and should be read with care.