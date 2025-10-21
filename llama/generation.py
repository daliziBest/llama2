# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import json
import os
import sys
import time
from pathlib import Path
from typing import List, Literal, Optional, Tuple, TypedDict

import torch
import torch.nn.functional as F
from fairscale.nn.model_parallel.initialize import (
    get_model_parallel_rank,
    initialize_model_parallel,
    model_parallel_is_initialized,
)

from llama.model import ModelArgs, Transformer
from llama.tokenizer import Tokenizer

Role = Literal["system", "user", "assistant"]


class Message(TypedDict):
    role: Role
    content: str


class CompletionPrediction(TypedDict, total=False):
    generation: str
    tokens: List[str]  # not required
    logprobs: List[float]  # not required


class ChatPrediction(TypedDict, total=False):
    generation: Message
    tokens: List[str]  # not required
    logprobs: List[float]  # not required


Dialog = List[Message]

B_INST, E_INST = "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"


class Llama:
    # build 是一个静态方法，负责初始化模型并行环境、加载检查点和构建 Llama 实例：
    @staticmethod
    def build(
        ckpt_dir: str,
        tokenizer_path: str,
        max_seq_len: int,
        max_batch_size: int,
        model_parallel_size: Optional[int] = None,
    ) -> "Llama":
        # 检查是否已初始化分布式环境，如果没有，则使用 NCCL 后端初始化
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group("nccl")
        # 初始化模型并行环境
        if not model_parallel_is_initialized():
            if model_parallel_size is None:
                model_parallel_size = int(os.environ.get("WORLD_SIZE", 1))
            initialize_model_parallel(model_parallel_size)

        # 确定当前进程的本地排名（local_rank），并将当前 GPU 设置为该排名
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)

        # seed must be the same in all processes
        torch.manual_seed(1)

        # 仅允许主进程（local_rank == 0）输出日志，其他进程则将标准输出重定向到 /dev/null
        if local_rank > 0:
            sys.stdout = open(os.devnull, "w")

        start_time = time.time()
        # 加载检查点文件
        # glob 是 Path 对象的方法，用于根据通配符模式查找文件
        checkpoints = sorted(Path(ckpt_dir).glob("*.pth"))
        assert len(checkpoints) > 0, f"no checkpoint files found in {ckpt_dir}"
        # 检查检查点文件数量是否与模型并行大小匹配
        assert model_parallel_size == len(
            checkpoints
        ), f"Loading a checkpoint for MP={len(checkpoints)} but world size is {model_parallel_size}"
        # 从当前进程的模型并行排名中选择检查点文件
        ckpt_path = checkpoints[get_model_parallel_rank()]
        # 加载检查点文件，首先加载到 CPU 内存中
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        # 打开并读取模型参数配置文件 params.json
        with open(Path(ckpt_dir) / "params.json", "r") as f:
            params = json.loads(f.read())
        
        # 使用解析的参数和传入的配置创建 ModelArgs 实例
        model_args: ModelArgs = ModelArgs(
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            # 这里使用了 Python 的解包语法 **params 将字典中的所有键值对作为参数传入
            **params,
        )
        # 使用提供的分词器路径创建 Tokenizer 实例
        tokenizer = Tokenizer(model_path=tokenizer_path)
        # 从分词器中获取词汇表大小，并更新到模型参数中
        model_args.vocab_size = tokenizer.n_words
        # 将模型参数中的数据类型设置为半精度浮点数（HalfTensor）
        torch.set_default_tensor_type(torch.cuda.HalfTensor)
        model = Transformer(model_args)
        # 将加载的检查点状态字典应用到模型中
        model.load_state_dict(checkpoint, strict=False)
        print(f"Loaded in {time.time() - start_time:.2f} seconds")

        return Llama(model, tokenizer)

    def __init__(self, model: Transformer, tokenizer: Tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    # generate 是最核心的方法，实现了文本生成的主要逻辑
    # 返回一个元组，包含生成的 token 序列列表和可选的对数概率列表
    @torch.inference_mode()
    def generate(
        self,
        # 提示 token 序列列表（支持批量处理）
        prompt_tokens: List[List[int]],
        max_gen_len: int,
        temperature: float = 0.6,
        top_p: float = 0.9,
        logprobs: bool = False,
        # 是否在输出中包含输入提示，默认为 False
        echo: bool = False,
    ) -> Tuple[List[List[int]], Optional[List[List[float]]]]:
        params = self.model.params #模型参数
        bsz = len(prompt_tokens)   #计算批量大小
        assert bsz <= params.max_batch_size, (bsz, params.max_batch_size)

        min_prompt_len = min(len(t) for t in prompt_tokens) # 提示句子中最短的提示长度
        max_prompt_len = max(len(t) for t in prompt_tokens) # 提示句子中最长的提示长度
        assert max_prompt_len <= params.max_seq_len
        # 计算总生成长度，确保不超过模型的最大序列长度限制
        total_len = min(params.max_seq_len, max_gen_len + max_prompt_len) #最终要生成字总长度

        pad_id = self.tokenizer.pad_id #填充字
        # 预分配输出张量，使用填充 ID 初始化
        # 生成一个shape 为(提示token的组数,total_len) 初始字符为pad_id的tokens
        tokens = torch.full((bsz, total_len), pad_id, dtype=torch.long, device="cuda")
        # 将每个提示 token 序列复制到输出张量的对应位置
        for k, t in enumerate(prompt_tokens):
            tokens[k, : len(t)] = torch.tensor(t, dtype=torch.long, device="cuda") # 挨个取出prompt中的每个句子 放到tokens中
        # 如果需要计算对数概率，创建一个与 tokens 形状相同的张量用于存储对数概率
        if logprobs:
            token_logprobs = torch.zeros_like(tokens, dtype=torch.float)  # 定义一个跟tokens尺寸一致的概率token_logprobs

        prev_pos = 0
        # 创建一个布尔张量，标记每个序列是否已生成结束标记
        eos_reached = torch.tensor([False] * bsz, device="cuda") # 用于判断prompt中的每个句子是否已经处理完成
        # 创建输入文本掩码，标记非填充 token 的位置
        input_text_mask = tokens != pad_id #mask 标记那些不是填充字的地方
        # 从最小提示长度开始，迭代生成直到总长度
        for cur_pos in range(min_prompt_len, total_len):
            # 每次迭代时，将当前已生成的部分作为输入，通过模型前向传播获取 logits
            # logits维度: (bsz, seqlen, vocab_size)
            logits = self.model.forward(tokens[:, prev_pos:cur_pos], prev_pos) # 以每个句子中的[prev_pos:cur_pos]部分作为输入去推理
            # 推理时可以先忽略logprobs，后面再看
            if logprobs:
                # 如果开启了计算概率，就会把当前输出的序列logits，与原始提示中的序列右移一位之后
                token_logprobs[:, prev_pos + 1 : cur_pos + 1] = -F.cross_entropy(
                    input=logits.transpose(1, 2),
                    target=tokens[:, prev_pos + 1 : cur_pos + 1], #shape=(bst,cur_pos-prev_pos)
                    reduction="none",
                    ignore_index=pad_id, #这里需要注意一下，ignore_index参数的作用是忽略target中为pad_id所对应的logits分量
                                        #也就说当target右移到了pad_id，那么他与logits计算的loss不对整体loss产生影响，也就是你预测的是啥就是啥
                                        #target也不知道正确答案了
                )
            # 如果温度 > 0，使用带温度的 softmax 和 top-p 采样
            if temperature > 0:
                probs = torch.softmax(logits[:, -1] / temperature, dim=-1) #带温度系数的softmax
                next_token = sample_top_p(probs, top_p) #按sample_top_p的方式取next_token
            # 否则，直接选择概率最大的 token（贪婪解码）
            else:
                # 这里 logits[:, -1] 省略了第 2 维（默认取全部），等价于 [:, -1, :]
                # logits[:, -1] 维度 [bsz， num_words]
                next_token = torch.argmax(logits[:, -1], dim=-1) #之间取概率最大的next_token
            # 将张量展平为一维张量
            next_token = next_token.reshape(-1)
            # only replace token if prompt has already been generated
            # cur_pos是新生成内容预计要放到的位置
            # 这里的作用是，只有当input_text_mask[:, cur_pos]为True时，才会用next_token替换tokens[:, cur_pos]
            # 否则，保持原始 tokens 中的值不变
            next_token = torch.where(
                input_text_mask[:, cur_pos], tokens[:, cur_pos], next_token
            )
            tokens[:, cur_pos] = next_token
            # 更新 eos_reached 标记，如果在非输入位置生成了结束标记
            eos_reached |= (~input_text_mask[:, cur_pos]) & (
                next_token == self.tokenizer.eos_id
            )
            # 输出变下一次输入起始位置
            prev_pos = cur_pos
            if all(eos_reached):
                break

        if logprobs:
            token_logprobs = token_logprobs.tolist()
        # 初始化输出列表
        out_tokens, out_logprobs = [], []
        for i, toks in enumerate(tokens.tolist()):
            # cut to max gen len
            # 根据 echo 参数决定是否包含输入提示
            start = 0 if echo else len(prompt_tokens[i])
            # 裁剪生成序列到指定的最大生成长度
            toks = toks[start : len(prompt_tokens[i]) + max_gen_len]
            probs = None
            if logprobs:
                probs = token_logprobs[i][start : len(prompt_tokens[i]) + max_gen_len]
            # cut to eos tok if any
            # 如果生成了结束标记，裁剪序列到结束标记之前
            if self.tokenizer.eos_id in toks:
                eos_idx = toks.index(self.tokenizer.eos_id)
                toks = toks[:eos_idx]
                probs = probs[:eos_idx] if logprobs else None
            out_tokens.append(toks)
            out_logprobs.append(probs)
        return (out_tokens, out_logprobs if logprobs else None)

    # 为用户提供了一个简洁的接口来生成文本内容
    def text_completion(
        self,
        prompts: List[str],
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_gen_len: Optional[int] = None,
        logprobs: bool = False,
        echo: bool = False,
    ) -> List[CompletionPrediction]:
        if max_gen_len is None:
            # 减 1 是为了给起始标记(bos)留出空间，确保不会超出模型的序列长度限制
            max_gen_len = self.model.params.max_seq_len - 1
        # 将每个文本提示转换为 token 序列
        prompt_tokens = [self.tokenizer.encode(x, bos=True, eos=False) for x in prompts]
        generation_tokens, generation_logprobs = self.generate(
            prompt_tokens=prompt_tokens,
            max_gen_len=max_gen_len,
            temperature=temperature,
            top_p=top_p,
            logprobs=logprobs,
            echo=echo,
        )
        if logprobs:
            return [
                {
                    "generation": self.tokenizer.decode(t),
                    "tokens": [self.tokenizer.decode(x) for x in t],
                    "logprobs": logprobs_i,
                }
                for t, logprobs_i in zip(generation_tokens, generation_logprobs)
            ]
        # 每个结果只包含将 token 序列解码后的完整文本
        return [{"generation": self.tokenizer.decode(t)} for t in generation_tokens]

    # 提供的高级对话补全 API，专为处理多轮对话场景设计
    def chat_completion(
        self,
        dialogs: List[Dialog],
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_gen_len: Optional[int] = None,
        logprobs: bool = False,
    ) -> List[ChatPrediction]:
        if max_gen_len is None:
            max_gen_len = self.model.params.max_seq_len - 1
        # 初始化一个列表用于存储编码后的对话 token
        prompt_tokens = []
        for dialog in dialogs:
            if dialog[0]["role"] == "system":
                # 如果第一个消息是系统提示，则将其与第二条消息合并
                # - 使用 B_SYS 和 E_SYS 标记包裹系统提示内容
                # - 将合并后的内容作为新的第一条用户消息
                # - 保留后续所有消息
                dialog = [
                    {
                        "role": dialog[1]["role"],
                        "content": B_SYS
                        + dialog[0]["content"]
                        + E_SYS
                        + dialog[1]["content"],
                    }
                ] + dialog[2:]
            # 验证对话格式是否正确：
            # - 奇数索引（从0开始）的消息必须是用户消息
            # - 偶数索引的消息必须是助手消息
            assert all([msg["role"] == "user" for msg in dialog[::2]]) and all(
                [msg["role"] == "assistant" for msg in dialog[1::2]]
            ), (
                "model only supports 'system', 'user' and 'assistant' roles, "
                "starting with 'system', then 'user' and alternating (u/a/u/a/u...)"
            )
            # 这是对话处理的核心部分，使用 sum 函数合并多轮对话的 token 序列（合并为一个列表）
            dialog_tokens: List[int] = sum(
                [
                    # - 对每对消息，构建标准的对话模板 {B_INST} 提示内容 {E_INST} 回复内容
                    self.tokenizer.encode(
                        f"{B_INST} {(prompt['content']).strip()} {E_INST} {(answer['content']).strip()} ",
                        bos=True,
                        eos=True,
                    )
                    for prompt, answer in zip(
                        # 最后一个用户消息没有配对
                        dialog[::2],
                        dialog[1::2],
                    )
                ],
                [],
            )
            # 确保对话的最后一条消息必须是用户消息
            assert (
                dialog[-1]["role"] == "user"
            ), f"Last message must be from user, got {dialog[-1]['role']}"
            dialog_tokens += self.tokenizer.encode(
                f"{B_INST} {(dialog[-1]['content']).strip()} {E_INST}",
                bos=True,
                eos=False,
            )
            prompt_tokens.append(dialog_tokens)

        generation_tokens, generation_logprobs = self.generate(
            prompt_tokens=prompt_tokens,
            max_gen_len=max_gen_len,
            temperature=temperature,
            top_p=top_p,
            logprobs=logprobs,
        )
        if logprobs:
            return [
                {
                    "generation": {
                        "role": "assistant",
                        "content": self.tokenizer.decode(t),
                    },
                    "tokens": [self.tokenizer.decode(x) for x in t],
                    "logprobs": logprobs_i,
                }
                for t, logprobs_i in zip(generation_tokens, generation_logprobs)
            ]
        return [
            {"generation": {"role": "assistant", "content": self.tokenizer.decode(t)}}
            for t in generation_tokens
        ]

# 实现top-p（nucleus）采样策略的核心函数，用于从概率分布中选择下一个token。
# probs.shape [batch_size, vocab_size]
def sample_top_p(probs, p):
    #从给定的概率分布中采样一个token，采样的方式是先对概率进行排序，然后计算累积概率，
    #然后选择累积概率小于p的部分，最后在这部分中随机选择一个token。
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True) #给定的概率降序排序
    # 这行代码计算累积概率分布
    # probs_sum ：累积概率值，其中每个位置的值是 probs_sort 中从开始到该位置的所有值的和
    probs_sum = torch.cumsum(probs_sort, dim=-1) #从第一个元素开始，依次将序列中的每个元素与前面所有元素的和相加得到的
    # 为什么要减去 probs_sort ？因为我们需要找到刚好不包含当前元素时累积概率是否已经超过p
    # 不一定非得这么写
    mask = probs_sum - probs_sort > p 
    # 这行代码将掩码为True的位置的概率值设置为0，这些是累积概率超过p阈值的token
    probs_sort[mask] = 0.0 #将累计和减去当前值>p的地方全部置0,留下来的就是概率较大的
    # 对剩余的概率进行重新归一化
    # 由于我们将部分概率置为0，需要确保剩余概率的总和仍为1，以便进行正确的随机采样
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    # multinomial 按照给定的概率分布进行多项式采样
    next_token = torch.multinomial(probs_sort, num_samples=1) # 从归一化之后的样本抽取一个样本
    # 使用PyTorch的gather函数将采样得到的排序后的索引映射回原始词汇表的索引
    next_token = torch.gather(probs_idx, -1, next_token) #从原始probs_idx找到next_token所对应的index
    return next_token