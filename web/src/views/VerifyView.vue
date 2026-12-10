<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { errorMessage, getRecognitionSettings, verifyImages } from '../api'
import type { VerifyData } from '../types'
import ImagePicker from '../components/ImagePicker.vue'

const fileA = ref<File | null>(null)
const fileB = ref<File | null>(null)
const threshold = ref<number | null>(null)
const settingsLoading = ref(false)
const loading = ref(false)
const error = ref('')
const result = ref<VerifyData | null>(null)

const canVerify = computed(
  () => Boolean(fileA.value && fileB.value && threshold.value !== null && !loading.value),
)

async function loadThreshold(): Promise<number | null> {
  settingsLoading.value = true
  try {
    const settings = await getRecognitionSettings()
    threshold.value = settings.one_to_one_threshold
    return settings.one_to_one_threshold
  } catch (exc) {
    threshold.value = null
    error.value = `无法读取 1:1 阈值：${errorMessage(exc)}`
    return null
  } finally {
    settingsLoading.value = false
  }
}

function setFileA(file: File | null) {
  fileA.value = file
}

function setFileB(file: File | null) {
  fileB.value = file
}

async function verify() {
  if (!fileA.value || !fileB.value) {
    ElMessage.warning('请选择两张图片')
    return
  }
  const currentThreshold = await loadThreshold()
  if (currentThreshold === null) return
  loading.value = true
  error.value = ''
  result.value = null
  try {
    result.value = await verifyImages(fileA.value, fileB.value, currentThreshold)
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    loading.value = false
  }
}

onMounted(loadThreshold)
</script>

<template>
  <div class="page">
    <h1 class="page-title">1:1 人脸验证</h1>
    <p class="page-subtitle">
      两张图片会自动检测、对齐并提取 512 维特征；匹配阈值统一使用设置页配置。
    </p>

    <el-row :gutter="18">
      <el-col :span="10">
        <el-card shadow="never" class="section-card">
          <template #header>图片 A</template>
          <ImagePicker label="选择图片 A" @change="setFileA" />
        </el-card>
      </el-col>
      <el-col :span="10">
        <el-card shadow="never" class="section-card">
          <template #header>图片 B</template>
          <ImagePicker label="选择图片 B" @change="setFileB" />
        </el-card>
      </el-col>
      <el-col :span="4">
        <el-card shadow="never" class="section-card" v-loading="settingsLoading">
          <template #header>识别设置</template>
          <div class="muted">当前 1:1 阈值</div>
          <div class="metric">{{ threshold === null ? '-' : threshold.toFixed(6) }}</div>
          <div class="muted" style="margin-top: 8px">
            阈值在“设置 → 识别参数”中统一修改，验证页面不提供输入。
          </div>
          <el-button
            type="primary"
            class="full-width"
            style="margin-top: 14px"
            :loading="loading"
            :disabled="!canVerify"
            @click="verify"
          >
            执行验证
          </el-button>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never">
      <template #header>验证结果</template>
      <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" />
      <div v-if="!result && !error" class="empty-hint">尚未执行验证</div>
      <div v-if="result">
        <div class="toolbar">
          <el-tag :type="result.is_match ? 'success' : 'danger'" size="large">
            {{ result.is_match ? '匹配' : '不匹配' }}
          </el-tag>
          <div>相似度：<strong>{{ result.similarity.toFixed(6) }}</strong></div>
          <div>阈值：{{ result.threshold.toFixed(6) }}</div>
          <div class="muted">Checkpoint：{{ result.checkpoint_sha256_prefix }}</div>
        </div>
        <el-alert
          type="info"
          :closable="false"
          show-icon
          title="相似度是余弦分数，不是概率，也不等于真实部署认证结论。"
        />
      </div>
    </el-card>
  </div>
</template>
