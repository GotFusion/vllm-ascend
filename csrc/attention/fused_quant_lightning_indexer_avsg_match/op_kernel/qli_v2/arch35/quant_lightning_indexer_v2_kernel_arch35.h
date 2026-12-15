/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_lightning_indexer_v2_kernel_arch35.h
 * \brief
 */

#ifndef QUANT_LIGHTNING_INDEXER_V2_KERNEL_H
#define QUANT_LIGHTNING_INDEXER_V2_KERNEL_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "quant_lightning_indexer_v2_common_arch35.h"
#include "quant_lightning_indexer_v2_service_vector_arch35.h"
#include "quant_lightning_indexer_v2_service_cube_arch35.h"
#include "../../avsg_decode_inputs.h"
#include "../../avsg_v2_scheduler.h"

#include "common/lightning_indexer_v2_kernel_base_arch35.h"

namespace QLIV2Kernel {
using namespace QLIV2Common;
using namespace matmul;
using AscendC::CacheMode;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

// 由于S2循环前，RunInfo还没有赋值，使用TempLoopInfo临时存放B、N、S1轴相关的信息
// 同时减少重复计算
struct TempLoopInfo {
    uint32_t bN2Idx = 0;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;
    uint32_t gS1Idx = 0U;
    uint32_t gS1LoopEnd = 0U;  // gS1方向循环的结束Idx
    uint32_t s2LoopEnd = 0U;   // S2方向循环的结束Idx
    uint32_t actS1Size = 1ULL; // 当前Batch循环处理的S1轴的实际大小
    uint32_t actS2Size = 0ULL;
    uint32_t actS2SizeOrig = 0ULL; // 压缩前s2
    bool curActSeqLenIsZero = false;
    bool needDealActS1LessThanS1 = false; // S1的实际长度小于shape的S1长度时，是否需要清理输出
    uint32_t actMBaseSize = 0U;           // m轴(gS1)方向实际大小
    uint32_t mBasicSizeTail = 0U;         // gS1方向循环的尾基本块大小
    uint32_t s2BasicSizeTail = 0U;        // S2方向循环的尾基本块大小
    uint32_t validS2Len = 0U;
    bool isNeedLD = false; // 该基本块是否需要LD
};

template <typename QLIV2T>
class QLIV2Preload {
public:
    __aicore__ inline QLIV2Preload(){};
    __aicore__ inline void Init(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* weights,
                                __gm__ uint8_t* queryScale, __gm__ uint8_t* keyScale, __gm__ uint8_t* cuSeqlensQ,
                                __gm__ uint8_t* sequsedQ, __gm__ uint8_t* qliV2SequsedK,
                                __gm__ uint8_t* qliV2CmpResidualK, __gm__ uint8_t* blockTable,
                                __gm__ uint8_t* sparseIndices, __gm__ uint8_t* workspace,
                                const QLIV2TilingData* __restrict tiling, TPipe* tPipe,
                                const avsg_v2::CorePlan& schedule, avsg_fusion::LocalTopkRow* retained,
                                const avsg_v2::DecodeInputs& inputs);
    __aicore__ inline void Process();

    // =================================类型定义区=================================
    using Q_T = typename QLIV2T::queryType;
    using K_T = typename QLIV2T::keyType;
    using OUT_T = typename QLIV2T::outputType;
    static constexpr bool PAGE_ATTENTION = QLIV2T::pageAttention;
    static constexpr LI_LAYOUT Q_LAYOUT_T = QLIV2T::layout;
    static constexpr LI_LAYOUT K_LAYOUT_T = QLIV2T::keyLayout;
    using W_T = typename QLIV2T::weightType;
    using SCORE_T = typename QLIV2T::scoreType;
    using SCALE_T = typename QLIV2T::scaleType;
    using WEIGHT_T = typename QLIV2T::weightType;
    static constexpr bool IS_MX = QLIV2T::isMx;
    static constexpr bool IS_HIFLOAT4 = QLIV2T::isHiFloat4;

    QLIV2Matmul<QLIV2T> matmulService;
    QLIV2Vector<QLIV2T> qliV2VectorService;

    // =================================常量区=================================
    static constexpr uint32_t SYNC_C1_V1_FLAG = 4;
    static constexpr uint32_t SYNC_V1_C1_FLAG = 5;

    static constexpr uint32_t M_BASE_SIZE = 256;
    static constexpr uint32_t M_BASE_SIZE_SMALL = 128;
    static constexpr uint32_t S1_BASE_SIZE = 4;
    static constexpr uint32_t S1_BASE_SIZE_SMALL = 2;
    static constexpr uint32_t S2_BASE_SIZE = 128;
    static constexpr uint32_t HEAD_DIM = 128;
    static constexpr uint32_t K_HEAD_NUM = 1;
    static constexpr uint32_t GM_ALIGN_BYTES = 512;
    static constexpr uint32_t TOPK_6K = 6144;
    static constexpr int64_t LD_PREFETCH_LEN = 2;
    // for workspace double
    static constexpr uint32_t WS_DOUBLE = 2;

protected:
    TPipe* pipe = nullptr;

    // offset
    uint64_t queryCoreOffset = 0ULL;
    uint64_t keyCoreOffset = 0ULL;
    uint64_t qScaleCoreOffset = 0ULL; // MX场景qScale偏移
    uint64_t keyScaleCoreOffset = 0ULL;
    uint64_t weightsCoreOffset = 0ULL;
    uint64_t indiceOutCoreOffset = 0ULL;
    uint64_t valueOutCoreOffset = 0ULL;
    uint64_t outputIdxCoreOffset = 0ULL;
    const avsg_v2::CorePlan* plan;
    GlobalTensor<SCORE_T> scores;
    bool isOutputIdxOffsetValid = false;
    bool hasCuSeqlensQ = false;
    bool hasCuSeqlensK = false;
    bool hasSequsedQ = false;
    bool hasSequsedK = false;
    bool hasCmpResidualK = false;
    // ================================Global Buffer区=================================
    GlobalTensor<Q_T> queryGm;
    GlobalTensor<K_T> keyGm;
    GlobalTensor<WEIGHT_T> weightsGm;
    GlobalTensor<bfloat16_t> mxQueryScaleGmBf16;
    GlobalTensor<bfloat16_t> mxKeyScaleGmBf16;
    GlobalTensor<SCALE_T> qScaleGm;
    GlobalTensor<SCALE_T> kScaleGm;

    GlobalTensor<int32_t> indiceOutGm;
    GlobalTensor<bfloat16_t> valueOutGm;
    GlobalTensor<int32_t> blockTableGm;
    GlobalTensor<int32_t> outputIdxOffsetGm;
    GlobalTensor<uint32_t> cuSeqlensQGm;
    GlobalTensor<uint32_t> cuSeqlensKGm;
    GlobalTensor<uint32_t> sequsedQGm;
    GlobalTensor<uint32_t> sequsedKGm;
    GlobalTensor<uint32_t> cmpResidualKGm;

    // ================================类成员变量====================================
    // aic、aiv核信息
    uint32_t qliV2BlockIndex = 0U;
    uint32_t qliV2AiCoreIndex = 0U;

    QLIV2Common::ConstInfo qliV2KernelConstInfo{};
    TempLoopInfo qliV2LoopInfo{};
    QLIV2Common::SplitCoreInfo qliV2SplitInfo{};
    QLIV2Common::LdSplitCoreInfo qliV2LoadInfo{};

    // ================================Init functions==================================
    __aicore__ inline void InitTilingData(const QLIV2TilingData* __restrict tilingData);
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t* cuSeqlensQ, __gm__ uint8_t* cuSeqlensK,
                                            __gm__ uint8_t* sequsedQ, __gm__ uint8_t* qliV2SequsedK,
                                            __gm__ uint8_t* qliV2CmpResidualK);
    // ================================Process functions================================
    __aicore__ inline void ProcessMain();
    __aicore__ inline void ProcessBaseBlock(uint32_t loop, uint64_t s2LoopIdx, QLIV2Common::RunInfo qliV2KernelRunInfo,
                                            uint32_t qScaleLoop, uint32_t kScaleLoop);
    __aicore__ inline void ProcessDecode();
    // ================================Params Calc=====================================
    __aicore__ inline void CalcGS1LoopParams(uint32_t bN2Idx);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx);
    __aicore__ inline uint32_t GetActualSeqLen(uint32_t bIdx, uint32_t actualLenDims, bool isAccumSeq,
                                               GlobalTensor<uint32_t>& cuSeqlensQGm, GlobalTensor<uint32_t>& sequsedQGm,
                                               uint32_t defaultSeqLen);
    __aicore__ inline uint32_t GetActualSeqLenKey(uint32_t bIdx, uint32_t actualLenDims, uint32_t cmpResiduaKLenDims,
                                                  bool isAccumSeq, GlobalTensor<uint32_t>& cuSeqlensKGm,
                                                  GlobalTensor<uint32_t>& sequsedKGm,
                                                  GlobalTensor<uint32_t>& cmpResidualKGm, uint32_t defaultSeqLen,
                                                  uint32_t cmpRatio);
    __aicore__ inline void GetS1S2ActualSeqLen(uint32_t bIdx, uint32_t& actS1Size, uint32_t& actS2Size,
                                               uint32_t& actS2SizeOrig);
    __aicore__ inline void CalcS2LoopParams(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx);
    __aicore__ inline void CalcRunInfo(uint32_t loop, uint32_t s2LoopIdx, QLIV2Common::RunInfo& qliV2KernelRunInfo,
                                       uint32_t qScaleLoop, uint32_t kScaleLoop);
    __aicore__ inline void DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx, uint32_t s1Start);
};

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::InitTilingData(const QLIV2TilingData* __restrict tilingData)
{
    qliV2KernelConstInfo.batchSize = tilingData->bSize;
    qliV2KernelConstInfo.qHeadNum = qliV2KernelConstInfo.gSize = tilingData->gSize;
    qliV2KernelConstInfo.kSeqSize = tilingData->s2Size;
    qliV2KernelConstInfo.qSeqSize = tilingData->s1Size;
    qliV2KernelConstInfo.attenMaskFlag = (tilingData->sparseMode == 3);
    qliV2KernelConstInfo.kCacheBlockSize = tilingData->blockSize;
    qliV2KernelConstInfo.kCacheBlockShift = tilingData->blockShift;
    qliV2KernelConstInfo.maxBlockNumPerBatch = tilingData->maxBlockNumPerBatch;
    qliV2KernelConstInfo.sparseCount = tilingData->sparseCount;
    qliV2KernelConstInfo.cmpRatio = tilingData->cmpRatio;
    qliV2KernelConstInfo.keyStride0 = tilingData->keyStride0;
    qliV2KernelConstInfo.keyDequantScaleStride0 = tilingData->keyDequantScaleStride0;
    qliV2KernelConstInfo.maxSeqlenQ = tilingData->maxSeqlenQ;
    qliV2KernelConstInfo.quantMode = tilingData->quantMode;
    qliV2KernelConstInfo.outputLayout = Q_LAYOUT_T; // 输出和输入形状一致
    if (Q_LAYOUT_T == LI_LAYOUT::TND) {
        qliV2KernelConstInfo.isAccumSeqS1 = true;
    }
    if (K_LAYOUT_T == LI_LAYOUT::TND) {
        qliV2KernelConstInfo.isAccumSeqS2 = true;
    }

    qliV2KernelConstInfo.kHeadNum = K_HEAD_NUM;
    qliV2KernelConstInfo.headDim = HEAD_DIM;
    if (qliV2KernelConstInfo.sparseCount > TOPK_6K) {
        qliV2KernelConstInfo.s1BaseSize = S1_BASE_SIZE_SMALL;
        qliV2KernelConstInfo.mBaseSizeMax = M_BASE_SIZE_SMALL;
    } else {
        qliV2KernelConstInfo.s1BaseSize = S1_BASE_SIZE;
        qliV2KernelConstInfo.mBaseSizeMax = M_BASE_SIZE;
    }
    qliV2KernelConstInfo.mBaseSize = qliV2KernelConstInfo.s1BaseSize * qliV2KernelConstInfo.gSize;
    // Reserve Fixpipe UB for the supported head count on both Cube and Vector.
    // The physical row capacity on each lane is half a full M tile (including the Q tail).
    qliV2KernelConstInfo.mBaseSizeMax = qliV2KernelConstInfo.mBaseSize;
    qliV2KernelConstInfo.mAlignSize = 2 * qliV2KernelConstInfo.gSize;
    qliV2KernelConstInfo.s2BaseSize = S2_BASE_SIZE;
    qliV2KernelConstInfo.returnValue = tilingData->returnValue;
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::InitBuffers()
{
    LIV2Common::InitBuffers(qliV2VectorService, matmulService, pipe);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::InitActualSeqLen(__gm__ uint8_t* cuSeqlensQ, __gm__ uint8_t* cuSeqlensK,
                                                              __gm__ uint8_t* sequsedQ, __gm__ uint8_t* qliV2SequsedK,
                                                              __gm__ uint8_t* qliV2CmpResidualK)
{
    if (cuSeqlensQ != nullptr) {
        cuSeqlensQGm.SetGlobalBuffer((__gm__ uint32_t*)cuSeqlensQ);
        hasCuSeqlensQ = true;
    }
    if (cuSeqlensK != nullptr) {
        cuSeqlensKGm.SetGlobalBuffer((__gm__ uint32_t*)cuSeqlensK);
        hasCuSeqlensK = true;
    }
    if (sequsedQ != nullptr) {
        sequsedQGm.SetGlobalBuffer((__gm__ uint32_t*)sequsedQ);
        hasSequsedQ = true;
    }
    if (qliV2SequsedK != nullptr) {
        sequsedKGm.SetGlobalBuffer((__gm__ uint32_t*)qliV2SequsedK);
        hasSequsedK = true;
    }
    if (qliV2CmpResidualK != nullptr) {
        cmpResidualKGm.SetGlobalBuffer((__gm__ uint32_t*)qliV2CmpResidualK);
        hasCmpResidualK = true;
    }
}

template <typename QLIV2T>
__aicore__ inline uint32_t QLIV2Preload<QLIV2T>::GetActualSeqLen(uint32_t bIdx, uint32_t actualLenDims, bool isAccumSeq,
                                                                 GlobalTensor<uint32_t>& cuSeqlensQGm,
                                                                 GlobalTensor<uint32_t>& sequsedQGm,
                                                                 uint32_t defaultSeqLen)
{
    return LIV2Common::GetActualSeqLen(bIdx, hasCuSeqlensQ, hasSequsedQ, cuSeqlensQGm, sequsedQGm, defaultSeqLen);
}

template <typename QLIV2T>
__aicore__ inline uint32_t QLIV2Preload<QLIV2T>::GetActualSeqLenKey(uint32_t bIdx, uint32_t actualLenDims,
                                                                    uint32_t cmpResiduaKLenDims, bool isAccumSeq,
                                                                    GlobalTensor<uint32_t>& cuSeqlensKGm,
                                                                    GlobalTensor<uint32_t>& sequsedKGm,
                                                                    GlobalTensor<uint32_t>& cmpResidualKGm,
                                                                    uint32_t defaultSeqLen, uint32_t cmpRatio)
{
    uint32_t residual = hasCmpResidualK ? cmpResidualKGm.GetValue(bIdx) : 0;
    if (hasSequsedK) {
        return sequsedKGm.GetValue(bIdx) * cmpRatio + residual;
    } else if (hasCuSeqlensK) {
        return (cuSeqlensKGm.GetValue(bIdx + 1) - cuSeqlensKGm.GetValue(bIdx)) * cmpRatio + residual;
    } else {
        return defaultSeqLen * cmpRatio + residual;
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::GetS1S2ActualSeqLen(uint32_t bIdx, uint32_t& actS1Size,
                                                                 uint32_t& actS2Size, uint32_t& actS2SizeOrig)
{
    actS1Size = GetActualSeqLen(bIdx, qliV2KernelConstInfo.actualLenQDims, qliV2KernelConstInfo.isAccumSeqS1,
                                cuSeqlensQGm, sequsedQGm, qliV2KernelConstInfo.qSeqSize);
    actS2SizeOrig =
        GetActualSeqLenKey(bIdx, qliV2KernelConstInfo.actualLenDims, qliV2KernelConstInfo.cmpResiduaKLenDims,
                           qliV2KernelConstInfo.isAccumSeqS2, cuSeqlensKGm, sequsedKGm, cmpResidualKGm,
                           qliV2KernelConstInfo.kSeqSize, qliV2KernelConstInfo.cmpRatio); // 压缩前的actS2Size
    actS2Size = actS2SizeOrig / qliV2KernelConstInfo.cmpRatio; // 真实使用的压缩后S2长度
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx, uint32_t s1Start)
{
    uint32_t tBase = 0U;
    uint32_t s1Count = qliV2LoopInfo.actS1Size;
    if (qliV2KernelConstInfo.outputLayout == LI_LAYOUT::TND) {
        tBase = cuSeqlensQGm.GetValue(bIdx);
        s1Count = cuSeqlensQGm.GetValue(bIdx + 1) - tBase;
    }
    LIV2Common::DealActSeqLenIsZero<LI_LAYOUT::TND, LI_LAYOUT::BSND>(bIdx, n2Idx, s1Start, tBase, s1Count,
                                                                     qliV2KernelConstInfo.sparseCount,
                                                                     qliV2KernelConstInfo, qliV2VectorService);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::Init(
    __gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* weights, __gm__ uint8_t* queryScale,
    __gm__ uint8_t* keyScale, __gm__ uint8_t* cuSeqlensQ, __gm__ uint8_t* sequsedQ, __gm__ uint8_t* qliV2SequsedK,
    __gm__ uint8_t* qliV2CmpResidualK, __gm__ uint8_t* blockTable, __gm__ uint8_t* sparseIndices,
    __gm__ uint8_t* workspace, const QLIV2TilingData* __restrict tiling, TPipe* tPipe,
    const avsg_v2::CorePlan& schedule, avsg_fusion::LocalTopkRow* retained, const avsg_v2::DecodeInputs& inputs)
{
    if ASCEND_IS_AIV {
        qliV2BlockIndex = GetBlockIdx(); // vec:0-47
        qliV2AiCoreIndex = qliV2BlockIndex / CVRATIO;
    } else {
        qliV2BlockIndex = GetBlockIdx(); // cube:0-23
        qliV2AiCoreIndex = qliV2BlockIndex;
    }

    InitTilingData(tiling);
    InitActualSeqLen(cuSeqlensQ, nullptr, sequsedQ, qliV2SequsedK, qliV2CmpResidualK);
    plan = &schedule;
    plan->CopyTo(qliV2SplitInfo, qliV2LoadInfo);
    pipe = tPipe;

    scores.SetGlobalBuffer(reinterpret_cast<__gm__ SCORE_T*>(workspace));
    const bool striped = plan->tier == avsg_v2::Tier::ScoreStripe;
    const uint32_t stride = striped ? plan->stripe.scoreStride : plan->workspace.scoreStride;
    // ProcessVec1 addresses S2 by its absolute key index even on a partial producer.
    const uint64_t producerBase = striped ? plan->stripe.scoreOffset - plan->stripe.firstKey :
        uint64_t(qliV2AiCoreIndex) * plan->workspace.s1BaseSize * stride;
    auto* ldScores = reinterpret_cast<__gm__ SCORE_T*>(workspace) + plan->workspace.scoreElements;
    GlobalTensor<SCORE_T> ldScoreGm;
    ldScoreGm.SetGlobalBuffer(ldScores);
    GlobalTensor<int32_t> ldIndexGm;
    ldIndexGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ldScores + plan->workspace.ldElements));

    if ASCEND_IS_AIV {
        indiceOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparseIndices));
        weightsGm.SetGlobalBuffer(reinterpret_cast<__gm__ WEIGHT_T*>(weights));
        blockTableGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable));
        if constexpr (IS_MX || IS_HIFLOAT4) {
            qliV2VectorService.InitVecInputTensor(weightsGm, indiceOutGm, blockTableGm, valueOutGm, outputIdxOffsetGm);
        } else {
            GlobalTensor<SCALE_T> qScaleGmForVec;
            GlobalTensor<SCALE_T> kScaleGmForVec;
            qScaleGmForVec.SetGlobalBuffer((__gm__ SCALE_T*)queryScale);
            kScaleGmForVec.SetGlobalBuffer((__gm__ SCALE_T*)keyScale);
            if constexpr (avsg_v2::kDisableKeyScaleL2) {
                kScaleGmForVec.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            }
            qliV2VectorService.InitVecInputTensor(weightsGm, indiceOutGm, blockTableGm, valueOutGm, outputIdxOffsetGm,
                                                  qScaleGmForVec, kScaleGmForVec);
        }
        qliV2VectorService.InitVecWorkspaceTensor(scores[producerBase], ldScoreGm, ldIndexGm);
        qliV2VectorService.SetHandoff(retained, stride);
        qliV2VectorService.InitParams(qliV2KernelConstInfo, qliV2LoadInfo, tiling);
    } else {
        matmulService.InitParams(qliV2KernelConstInfo, inputs.allQ1);
        queryGm.SetGlobalBuffer((__gm__ Q_T*)query);
        if constexpr (PAGE_ATTENTION) {
            blockTableGm.SetGlobalBuffer((__gm__ int32_t*)blockTable);
        }
        keyGm.SetGlobalBuffer((__gm__ K_T*)key);
        if (inputs.disableKeyL2) {
            keyGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if constexpr (IS_MX || IS_HIFLOAT4) {
            mxQueryScaleGmBf16.SetGlobalBuffer((__gm__ bfloat16_t*)queryScale);
            mxKeyScaleGmBf16.SetGlobalBuffer((__gm__ bfloat16_t*)keyScale);
            matmulService.InitMm1GlobalTensor(blockTableGm, keyGm, queryGm, mxKeyScaleGmBf16, mxQueryScaleGmBf16);
        } else {
            matmulService.InitMm1GlobalTensor(blockTableGm, keyGm, queryGm);
        }
    }
    InitBuffers();
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::GetBN2Idx(uint32_t bN2Idx)
{
    LIV2Common::GetBN2Idx(qliV2LoopInfo, qliV2KernelConstInfo, bN2Idx);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::CalcS2LoopParams(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx)
{
    if (!qliV2KernelConstInfo.attenMaskFlag) {
        qliV2LoopInfo.validS2Len = qliV2LoopInfo.actS2Size;
    }
    LIV2Common::CalcS2LoopParams<true>(qliV2LoopInfo, qliV2KernelConstInfo, qliV2SplitInfo, bN2LoopIdx, gS1LoopIdx,
                                       qliV2KernelConstInfo.cmpRatio, &qliV2LoopInfo.validS2Len);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::CalcGS1LoopParams(uint32_t bN2LoopIdx)
{
    GetBN2Idx(bN2LoopIdx);
    GetS1S2ActualSeqLen(qliV2LoopInfo.bIdx, qliV2LoopInfo.actS1Size, qliV2LoopInfo.actS2Size,
                        qliV2LoopInfo.actS2SizeOrig);
    LIV2Common::CalcGS1LoopParams<Q_LAYOUT_T == LI_LAYOUT::BSND>(qliV2LoopInfo, qliV2KernelConstInfo, qliV2SplitInfo,
                                                                 bN2LoopIdx);
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::CalcRunInfo(uint32_t loop, uint32_t s2LoopIdx,
                                                         QLIV2Common::RunInfo& qliV2KernelRunInfo, uint32_t qScaleLoop,
                                                         uint32_t kScaleLoop)
{
    qliV2KernelRunInfo.validS2Len = qliV2LoopInfo.validS2Len;
    qliV2KernelRunInfo.qScaleLoop = qScaleLoop;
    qliV2KernelRunInfo.kScaleLoop = kScaleLoop;
    if (!LIV2Common::InitRunInfo(loop, s2LoopIdx, qliV2KernelRunInfo, qliV2LoopInfo, qliV2KernelConstInfo,
                                 qliV2SplitInfo, qliV2LoadInfo, isOutputIdxOffsetValid)) {
        return; // 需要验证， v1 时候需要runInfo
    }
    uint64_t qkHeadDim = qliV2KernelConstInfo.headDim;
    if constexpr (QLIV2T::isMxFp4) {
        qkHeadDim = qliV2KernelConstInfo.headDim / FP4_PACK_NUM;
    }
    if constexpr (IS_HIFLOAT4) {
        qkHeadDim = qliV2KernelConstInfo.headDim / HIFLOAT4_TWO;
    }
    if (qliV2KernelRunInfo.isFirstS2InnerLoop) {
        uint64_t actualSeqQPrefixSum;
        if constexpr (Q_LAYOUT_T == LI_LAYOUT::TND) {
            actualSeqQPrefixSum = cuSeqlensQGm.GetValue(qliV2KernelRunInfo.bIdx);
            if (hasSequsedQ) {
                uint32_t curSequsedQ = sequsedQGm.GetValue(qliV2KernelRunInfo.bIdx);
                uint32_t nextPrefixSum = cuSeqlensQGm.GetValue(qliV2KernelRunInfo.bIdx + 1);
                uint32_t curCuLensQ = nextPrefixSum - actualSeqQPrefixSum;
                if (curSequsedQ < curCuLensQ) {
                    qliV2KernelRunInfo.needTndPadding = true;
                    qliV2KernelRunInfo.curCuSeqlensQ = curCuLensQ;
                    qliV2KernelRunInfo.curSequsedQ = curSequsedQ;
                }
            }
        } else { // BSND
            actualSeqQPrefixSum = (qliV2KernelRunInfo.bIdx <= 0) ?
                                      0 :
                                      static_cast<uint64_t>(qliV2KernelRunInfo.bIdx) * qliV2KernelConstInfo.qSeqSize;
        }
        uint64_t tndBIdxOffset = actualSeqQPrefixSum * qliV2KernelConstInfo.qHeadNum * qkHeadDim;
        // B,S1,N1(N2,G),D
        queryCoreOffset = tndBIdxOffset + qliV2KernelRunInfo.gS1Idx * qliV2KernelConstInfo.mBaseSize * qkHeadDim;
        // B,S1,N1(N2,G)/T,N1(N2,G)
        weightsCoreOffset =
            actualSeqQPrefixSum * qliV2KernelConstInfo.qHeadNum + qliV2KernelRunInfo.n2Idx * qliV2KernelConstInfo.gSize;
        // B,S1,N2,k/T,N2,k
        indiceOutCoreOffset = actualSeqQPrefixSum * qliV2KernelConstInfo.kHeadNum * qliV2KernelConstInfo.sparseCount +
                              qliV2KernelRunInfo.n2Idx * qliV2KernelConstInfo.sparseCount;
        valueOutCoreOffset = actualSeqQPrefixSum * qliV2KernelConstInfo.kHeadNum * qliV2KernelConstInfo.sparseCount +
                             qliV2KernelRunInfo.n2Idx * qliV2KernelConstInfo.sparseCount;
        outputIdxCoreOffset = (actualSeqQPrefixSum + qliV2KernelRunInfo.gS1Idx * qliV2KernelConstInfo.s1BaseSize) *
                                  qliV2KernelConstInfo.kHeadNum +
                              qliV2KernelRunInfo.n2Idx;
        if constexpr (IS_MX) {
            // MX: qScale offset, shape [B, S1, N1, D/64, 2]
            uint64_t qScalePrefixSum = actualSeqQPrefixSum * qliV2KernelConstInfo.qHeadNum *
                                       (qliV2KernelConstInfo.headDim / MX_SCALE_GROUP_SIZE);
            uint64_t qScaleS1Offset = static_cast<uint64_t>(qliV2KernelRunInfo.gS1Idx) *
                                      qliV2KernelConstInfo.mBaseSize *
                                      (qliV2KernelConstInfo.headDim / MX_SCALE_GROUP_SIZE);
            qScaleCoreOffset = qScalePrefixSum + qScaleS1Offset;
        } else if constexpr (IS_HIFLOAT4) {
            uint64_t qScalePrefixSum = actualSeqQPrefixSum * qliV2KernelConstInfo.qHeadNum *
                                       (qliV2KernelConstInfo.headDim / HIFLOAT4_BLOCK_SIZE);
            uint64_t qScaleS1Offset = static_cast<uint64_t>(qliV2KernelRunInfo.gS1Idx) *
                                      qliV2KernelConstInfo.mBaseSize *
                                      (qliV2KernelConstInfo.headDim / HIFLOAT4_BLOCK_SIZE);
            qScaleCoreOffset = qScalePrefixSum + qScaleS1Offset;
        }
    }
    uint64_t actualSeqKPrefixSum;
    if constexpr (K_LAYOUT_T == LI_LAYOUT::TND) { // T N2 D, cu_seqlens_k
        actualSeqKPrefixSum = cuSeqlensKGm.GetValue(qliV2KernelRunInfo.bIdx);
    } else {
        actualSeqKPrefixSum =
            (qliV2KernelRunInfo.bIdx <= 0) ? 0 : qliV2KernelRunInfo.bIdx * qliV2KernelConstInfo.kSeqSize;
    }
    uint64_t tndBIdxOffsetForK = actualSeqKPrefixSum * qliV2KernelConstInfo.kHeadNum * qkHeadDim;
    keyCoreOffset = tndBIdxOffsetForK + qliV2KernelRunInfo.s2Idx * qliV2KernelConstInfo.s2BaseSize *
                                            qliV2KernelConstInfo.kHeadNum * qkHeadDim;
    uint64_t keyScaleS2Offset =
        actualSeqKPrefixSum + static_cast<uint64_t>(qliV2KernelRunInfo.s2Idx) * qliV2KernelConstInfo.s2BaseSize;
    if constexpr (IS_MX) {
        // MX: kScale offset, shape [B, S2, N2, D/64, 2]
        keyScaleCoreOffset =
            keyScaleS2Offset * qliV2KernelConstInfo.kHeadNum * (qliV2KernelConstInfo.headDim / MX_SCALE_GROUP_SIZE);
    } else if constexpr (IS_HIFLOAT4) {
        keyScaleCoreOffset =
            keyScaleS2Offset * qliV2KernelConstInfo.kHeadNum * (qliV2KernelConstInfo.headDim / HIFLOAT4_BLOCK_SIZE);
    } else {
        keyScaleCoreOffset = keyScaleS2Offset * qliV2KernelConstInfo.kHeadNum;
    }
    qliV2KernelRunInfo.tensorQueryOffset = queryCoreOffset;
    qliV2KernelRunInfo.tensorKeyOffset = keyCoreOffset;
    qliV2KernelRunInfo.tensorQScaleOffset = qScaleCoreOffset;
    qliV2KernelRunInfo.tensorKeyScaleOffset = keyScaleCoreOffset;
    qliV2KernelRunInfo.tensorWeightsOffset = weightsCoreOffset;
    qliV2KernelRunInfo.indiceOutOffset = indiceOutCoreOffset;
    qliV2KernelRunInfo.valueOutOffset = valueOutCoreOffset;
    qliV2KernelRunInfo.outputIdxCoreOffset = outputIdxCoreOffset;
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::Process()
{
    ProcessMain();
    ProcessDecode();
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::ProcessMain()
{
    if (!qliV2SplitInfo.isCoreEnable) {
        return;
    }

    if ASCEND_IS_AIV {
        qliV2VectorService.AllocEventID();
        CrossCoreSetFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_V>(QLIV2Common::ConstInfo::CROSS_VC_EVENT + 0);
        CrossCoreSetFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_V>(QLIV2Common::ConstInfo::CROSS_VC_EVENT + 1);
    } else {
        matmulService.AllocEventID();
    }

    QLIV2Common::RunInfo qliV2KernelRunInfo{};
    uint32_t gloop = 0;
    uint32_t qScaleLoop = 0;
    for (uint32_t bN2LoopIdx = qliV2SplitInfo.bN2Start; bN2LoopIdx <= qliV2SplitInfo.bN2End; bN2LoopIdx++) {
        CalcGS1LoopParams(bN2LoopIdx);
        if (qliV2LoopInfo.curActSeqLenIsZero) {
            DealActSeqLenIsZero(qliV2LoopInfo.bIdx, qliV2LoopInfo.n2Idx, 0U);
            continue;
        }
        for (uint32_t gS1LoopIdx = qliV2SplitInfo.gS1Start; gS1LoopIdx <= qliV2LoopInfo.gS1LoopEnd; gS1LoopIdx++) {
            CalcS2LoopParams(bN2LoopIdx, gS1LoopIdx);
            uint32_t kScaleLoop = 0;
            qliV2KernelRunInfo.s2Start = qliV2SplitInfo.s2Start;
            qliV2KernelRunInfo.s2LoopEnd = qliV2LoopInfo.s2LoopEnd;
            for (int s2LoopIdx = qliV2SplitInfo.s2Start; s2LoopIdx <= qliV2LoopInfo.s2LoopEnd; s2LoopIdx++) {
                if ((s2LoopIdx - qliV2SplitInfo.s2Start) % 16 == 0) {
                    ++kScaleLoop;
                }
                ProcessBaseBlock(gloop, s2LoopIdx, qliV2KernelRunInfo, qScaleLoop, kScaleLoop);
                ++gloop;
            }
            ++qScaleLoop;
            qliV2SplitInfo.s2Start = 0;
        }
        if (qliV2LoopInfo.needDealActS1LessThanS1) {
            DealActSeqLenIsZero(qliV2LoopInfo.bIdx, qliV2LoopInfo.n2Idx, qliV2LoopInfo.actS1Size);
        }
        qliV2SplitInfo.gS1Start = 0;
    }

    if ASCEND_IS_AIV {
        qliV2VectorService.FreeEventID();
    } else {
        matmulService.FreeEventID();
        CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(QLIV2Common::ConstInfo::CROSS_VC_EVENT +
                                                                              0);
        CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(QLIV2Common::ConstInfo::CROSS_VC_EVENT +
                                                                              1);
#if CVRATIO > 1
        CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_VC_EVENT + 0 + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
        CrossCoreWaitFlag<QLIV2Common::ConstInfo::QLIV2_SYNC_MODE4, PIPE_FIX>(
            QLIV2Common::ConstInfo::CROSS_VC_EVENT + 1 + QLIV2Common::ConstInfo::AIV0_AIV1_OFFSET);
#endif
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::ProcessBaseBlock(uint32_t loop, uint64_t s2LoopIdx,
                                                              QLIV2Common::RunInfo qliV2KernelRunInfo,
                                                              uint32_t qScaleLoop, uint32_t kScaleLoop)
{
    CalcRunInfo(loop, s2LoopIdx, qliV2KernelRunInfo, qScaleLoop, kScaleLoop);
    if ASCEND_IS_AIC {
        matmulService.ComputeMm1(qliV2KernelRunInfo);
    } else {
        if (qliV2KernelRunInfo.needTndPadding) {
            qliV2VectorService.DoTndPadding(qliV2KernelRunInfo);
        }
        qliV2VectorService.ProcessVec1(qliV2KernelRunInfo);
        if (plan->tier == avsg_v2::Tier::LongDecode && qliV2KernelRunInfo.isLastS2InnerLoop) {
            qliV2VectorService.ProcessTopK(qliV2KernelRunInfo);
        }
    }
}

template <typename QLIV2T>
__aicore__ inline void QLIV2Preload<QLIV2T>::ProcessDecode()
{
    if ASCEND_IS_AIV {
        if (!plan->hasAnyReduction) {
            return;
        }
        // FreeEventID drains the last MTE3 score/candidate writes on each active
        // producer. Every Vector lane enters this barrier, including idle producers.
        SyncAll();
        if (!plan->reduction.enabled) {
            return;
        }
        if (plan->tier == avsg_v2::Tier::ScoreStripe) {
            // The reducer can own a different request than its Cube's score stripe.
            const auto& reduce = plan->reduction;
            QLIV2Common::RunInfo info{};
            GetS1S2ActualSeqLen(reduce.batch, info.actS1Size, info.actS2Size, info.actS2SizeOrig);
            info.indiceOutOffset = uint64_t(cuSeqlensQGm.GetValue(reduce.batch)) * qliV2KernelConstInfo.sparseCount;
            qliV2VectorService.SetScoreRows(scores[reduce.scoreBase], reduce.scoreStride);
            qliV2VectorService.AllocEventID();
            qliV2VectorService.ProcessTopK(info, &reduce);
            qliV2VectorService.FreeEventID();
        } else {
            qliV2VectorService.InitLDBuffers(pipe, qliV2LoadInfo);
            ICachePreLoad(LD_PREFETCH_LEN);
            qliV2VectorService.ProcessLD();
        }
    }
}

} // namespace QLIV2Kernel
#endif // QUANT_LIGHTNING_INDEXER_V2_KERNEL_H
