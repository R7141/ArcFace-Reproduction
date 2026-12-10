<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import {
  errorMessage,
  getRecognitionSettings,
  getToken,
  health,
  saveRecognitionSettings,
  setToken,
  systemInfo,
} from '../api'
import type { HealthData, SystemInfo } from '../types'
import IdentityManager from '../components/IdentityManager.vue'

const info = ref<SystemInfo | null>(null)
const healthData = ref<HealthData | null>(null)
const loading = ref(false)
const error = ref('')
const token = ref(getToken())
const thresholdText = ref('')
const currentThreshold = ref<number | null>(null)
const thresholdSaving = ref(false)
const thresholdError = ref('')

async function load() {
  loading.value = true
  error.value = ''
  try {
    const [healthResult, systemResult] = await Promise.all([health(), systemInfo()])
    healthData.value = healthResult
    info.value = systemResult
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    loading.value = false
  }
  try {
    const settings = await getRecognitionSettings()
    currentThreshold.value = settings.one_to_one_threshold
    thresholdText.value = settings.one_to_one_threshold.toFixed(6)
  } catch (exc) {
    thresholdError.value = errorMessage(exc)
  }
}

function parseThreshold(): number | null {
  const value = Number(thresholdText.value.trim())
  if (!Number.isFinite(value) || value < -1 || value > 1) {
    thresholdError.value = '阈值必须是 [-1, 1] 内的有限数值'
    return null
  }
  return value
}

async function saveThreshold() {
  const value = parseThreshold()
  if (value === null) return
  thresholdSaving.value = true
  thresholdError.value = ''
  try {
    const saved = await saveRecognitionSettings(value)
    currentThreshold.value = saved.one_to_one_threshold
    thresholdText.value = saved.one_to_one_threshold.toFixed(6)
    ElMessage.success('1:1 验证阈值已保存')
  } catch (exc) {
    thresholdError.value = errorMessage(exc)
  } finally {
    thresholdSaving.value = false
  }
}

function saveToken() {
  setToken(token.value)
  ElMessage.success('访问令牌已保存到本机浏览器')
}

function clearToken() {
  token.value = ''
  setToken('')
  ElMessage.success('访问令牌已清除')
}

onMounted(load)
</script>

<template>
  <div class="page">
    <h1 class="page-title">设置</h1>
    <p class="page-subtitle">识别参数、身份管理和系统状态统一在这里配置。</p>

    <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" class="section-card" />
    <el-alert
      v-if="info?.mode === 'lan'"
      type="warning"
      :closable="false"
      show-icon
      title="当前为局域网模式：请仅用于可信私人网络，并妥善保管访问令牌。"
      class="section-card"
    />

    <el-card shadow="never" class="section-card">
      <template #header>识别参数</template>
      <div class="settings-grid">
        <div>
          <div class="muted">当前 1:1 验证阈值</div>
          <div class="metric">{{ currentThreshold === null ? '-' : currentThreshold.toFixed(6) }}</div>
        </div>
        <div>
          <div class="muted" style="margin-bottom: 6px">修改 1:1 验证阈值</div>
          <div class="toolbar" style="margin: 0">
            <el-input
              v-model="thresholdText"
              placeholder="例如 0.966501"
              style="max-width: 220px"
            />
            <el-button type="primary" :loading="thresholdSaving" @click="saveThreshold">
              保存配置
            </el-button>
          </div>
        </div>
      </div>
      <el-alert
        v-if="thresholdError"
        :title="thresholdError"
        type="error"
        show-icon
        :closable="false"
        style="margin-top: 14px"
      />
      <el-alert
        type="info"
        :closable="false"
        show-icon
        style="margin-top: 14px"
        title="阈值来源与限制"
      >
        <div class="muted">
          初始值 0.966501 来源于正式 LFW 十折评估中各折最佳阈值的算术平均值（精确
          0.9665014982223511），不是独立校准的生产环境阈值；正式评估使用预对齐 .bin，
          当前系统使用 SCRFD 重新检测/对齐，且未对 1:N/unknown 场景独立校准。
        </div>
      </el-alert>
    </el-card>

    <el-card shadow="never" class="section-card">
      <template #header>身份管理</template>
      <IdentityManager />
    </el-card>

    <el-card v-loading="loading" shadow="never" class="section-card">
      <template #header>系统信息</template>
      <el-descriptions :column="2" border>
        <el-descriptions-item label="运行模式">{{ info?.mode ?? '-' }}</el-descriptions-item>
        <el-descriptions-item label="服务状态">
          <el-tag :type="healthData?.status === 'ok' ? 'success' : 'danger'">
            {{ healthData?.status === 'ok' ? '运行中' : '未就绪' }}
          </el-tag>
        </el-descriptions-item>
        <el-descriptions-item label="ArcFace 模型">
          {{ info?.model_loaded ? '已加载' : '未加载' }}
        </el-descriptions-item>
        <el-descriptions-item label="数据库">{{ info?.database_loaded ? '已连接' : '不可用' }}</el-descriptions-item>
        <el-descriptions-item label="运行设备">{{ info?.device ?? '-' }}</el-descriptions-item>
        <el-descriptions-item label="特征维度">{{ info?.embedding_dim ?? '-' }}</el-descriptions-item>
        <el-descriptions-item label="人脸输入尺寸">112 × 112</el-descriptions-item>
        <el-descriptions-item label="SCRFD 检测器">
          {{ info?.model_loaded ? '已加载' : '未加载' }}
        </el-descriptions-item>
        <el-descriptions-item label="最大上传">
          {{ info ? Math.round(info.max_upload_bytes / 1024 / 1024) + ' MiB' : '-' }}
        </el-descriptions-item>
        <el-descriptions-item label="访问地址">{{ info?.access_url ?? '-' }}</el-descriptions-item>
        <el-descriptions-item label="Checkpoint 指纹">
          <span class="mono">{{ info?.checkpoint_sha256_prefix ?? '-' }}</span>
        </el-descriptions-item>
        <el-descriptions-item label="Extractor">{{ info?.extractor_version ?? '-' }}</el-descriptions-item>
      </el-descriptions>
      <div class="toolbar" style="margin-top: 14px; margin-bottom: 0">
        <el-button :loading="loading" @click="load">刷新状态</el-button>
        <el-button text @click="$router.push('/')">返回首页</el-button>
        <a href="/docs" target="_blank" rel="noreferrer">OpenAPI 文档</a>
      </div>
    </el-card>

    <el-card shadow="never">
      <template #header>局域网访问令牌</template>
      <div class="toolbar">
        <el-input
          v-model="token"
          type="password"
          show-password
          placeholder="LAN 模式访问令牌"
          style="max-width: 420px"
        />
        <el-button type="primary" @click="saveToken">保存到本机</el-button>
        <el-button @click="clearToken">清除</el-button>
      </div>
      <div class="muted">
        令牌仅保存在当前浏览器的 localStorage；本机模式不需要。请勿在公共电脑保存。
      </div>
    </el-card>
  </div>
</template>
