Tokens
Text ke chhote tukde. Model letters nahi, tokens padhta hai.
Bolo: "Cost aur context, dono tokens mein count hote hain, words mein nahi."
2
Model weights
Training mein seekhe hue numbers. Yahi model hai.
Bolo: "7B model ka matlab 7 billion weights. 16-bit pe sirf weights ke liye lagbhag 14 GB."
3
Latency
Ek request ka jawab aane mein kitna time laga.
Bolo: "User latency mehsoos karta hai, average nahi. Isliye p95 dekhta hoon."
4
Throughput
Server ek second mein kul kitna kaam karta hai.
Bolo: "Tokens per second, saari requests milaake. Latency se alag cheez hai."
5
Context window
Ek baar mein model kitne tokens dekh sakta hai.
Bolo: "Input aur output, dono isi limit mein aate hain."
LEVEL 2 · THODA MUSHKIL
6
Batching
Kai requests ek saath GPU pe chalana.
Bolo: "Throughput badhta hai, par bada batch latency bhi badha sakta hai."
7
KV cache
Purane tokens ke Key aur Value save rakhna, taaki dobara na nikaalne pade.
Bolo: "Compute bachta hai, badle mein GPU memory lagti hai."
8
Quantization
Weights ko kam bits mein rakhna. 16-bit se 4-bit = lagbhag chauthai memory.
Bolo: "Memory kam hoti hai. Quality ka chhota nuksaan ho sakta hai, isliye evals chalata hoon."
9
Time to first token (TTFT)
Request bhejne se pehla token aane tak ka time.
Bolo: "Lamba prompt = bada prefill = zyada TTFT."
10 Inter-token latency (ITL)
Do tokens ke beech ka gap.
Bolo: "TTFT batata hai kab shuru hua, ITL batata hai kitna smooth chala."
@pratikgond.tech · comment SCORE
Page 2 / 3
MATLAB + INTERVIEW MEIN KYA BOLNA HAI
LEVEL 3 · YAHAN LOG CHUP
11 Continuous batching
Ek request khatam hote hi nayi andar. Poore batch ka wait nahi.
Bolo: "Static batching mein sabse lambi request sabko rokti hai. Yeh har step pe schedule karta hai."
12 Prefill vs decode
Prefill: poora prompt padhna. Decode: ek ek token likhna.
Bolo: "Prefill zyadatar compute pe atakta hai, decode memory bandwidth pe."
13 Prefix caching
Same shuruaat wale prompts ka KV cache dobara use karna.
Bolo: "System prompt same rakho aur shuru mein rakho, tabhi cache hit milega."
14 Paged attention
KV cache ko chhote blocks mein rakhna, OS ke pages jaise.
Bolo: "Ek bada tukda reserve nahi karna padta, toh memory waste kam. vLLM isi se mashhoor hua."
15 Tensor parallelism
Ek hi layer ke matrix ko kai GPUs mein baantna.
Bolo: "Model ek GPU mein na aaye tab. GPUs ko har layer pe baat karni padti hai, toh link fast
chahiye."
LEVEL 4 · BOSS LEVEL
16 Speculative decoding
Chhota model kuch tokens guess karta hai, bada model ek saath check karta hai.
Bolo: "Guess sahi toh ek step mein kai tokens. Sahi tarah karo toh output quality wahi rehti hai."
17 Disaggregated serving
Prefill aur decode alag alag GPUs pe chalana.
Bolo: "Dono ek doosre ko slow nahi karte, par KV cache ek GPU se doosre tak bhejna padta hai."
18 KV-aware routing
Request us server pe bhejna jiske paas uska cache pehle se hai.
Bolo: "Simple round robin prefix cache ka fayda gawa deta hai."
19 Expert parallelism
MoE model ke experts ko alag alag GPUs pe rakhna.
Bolo: "Har token kuch hi experts ke paas jaata hai, isliye load balance karna mushkil hai."
20 Goodput
Sirf woh requests jo time limit ke andar poori hui.
Bolo: "High throughput bekaar hai agar har jawab late aaye. Goodput asli kaam ginta hai."