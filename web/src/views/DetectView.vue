<script setup lang="ts">
import { computed, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { analyzeImage, errorMessage } from '../api'
import type { AnalyzeData } from '../types'
import ImagePicker from '../components/ImagePicker.vue'

const file = ref<File | null>(null)
const loading = ref(false)
const error = ref('')
const result = ref<AnalyzeData | null>(null)

const landmarkRows = computed(() =>
  (result.value?.landmarks ?? []).map((point, index) => ({
    index: index + 1,
    x: point[0].toFixed(2),
    y: point[1].toFixed(2),
  })),
)

function onFile(selected: File | null) {
  file.value = selected
  result.value = null
  error.value = ''
}

async function analyze() {
  if (!file.value) {
    ElMessage.warning('请先选择图片')
    return
  }
  loading.value = true
  error.value = ''
  try {
    result.value = await analyzeImage(file.value)
  } catch (exc) {
    error.value = errorMessage(exc)
    result.value = null
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="page">
    <h1 class="page-title">人脸检测与对齐</h1>
    <p class="page-subtitle">SCRFD 检测 + 五点对齐，输出 112×112 RGB 人脸。</p>

    <el-row :gutter="18">
      <el-col :span="10">
        <el-card shadow="never" class="section-card">
          <template #header>选择图片</template>
          <ImagePicker label="拖拽或选择一张图片" @change="onFile" />
          <el-button
            type="primary"
            class="full-width"
            style="margin-top: 14px"
            :loading="loading"
            :disabled="!file"
            @click="analyze"
          >
            检测并提取特征
          </el-button>
          <div class="muted" style="margin-top: 8px">
            默认只接受单张人脸；多脸或无人脸会返回明确错误。
          </div>
        </el-card>
      </el-col>

      <el-col :span="14">
        <el-card shadow="never" class="section-card">
          <template #header>检测结果</template>
          <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" />
          <div v-if="!result && !error" class="empty-hint">尚未执行检测</div>
          <div v-if="result">
            <div class="toolbar">
              <div>
                <div class="muted">对齐图（112×112）</div>
                <img
                  class="result-img"
                  :src="`data:${result.aligned_image_mime};base64,${result.aligned_image_base64}`"
                  alt="对齐图"
                />
              </div>
              <div class="grow"></div>
              <el-descriptions :column="1" border>
                <el-descriptions-item label="检测分数">{{ result.det_score.toFixed(4) }}</el-descriptions-item>
                <el-descriptions-item label="bbox">
                  <span class="mono">{{ result.bbox.map((v) => v.toFixed(1)).join(', ') }}</span>
                </el-descriptions-item>
                <el-descriptions-item label="特征维度">{{ result.embedding_dim }}</el-descriptions-item>
                <el-descriptions-item label="L2 norm">{{ result.embedding_norm.toFixed(6) }}</el-descriptions-item>
                <el-descriptions-item label="Checkpoint">
                  <span class="mono">{{ result.checkpoint_sha256_prefix }}</span>
                </el-descriptions-item>
              </el-descriptions>
            </div>
            <el-table :data="landmarkRows" size="small" border style="margin-top: 12px">
              <el-table-column prop="index" label="#" width="56" />
              <el-table-column prop="x" label="x" />
              <el-table-column prop="y" label="y" />
            </el-table>
          </div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>
