<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { errorMessage, featureStats, health, systemInfo } from '../api'
import type { HealthData, StatsData, SystemInfo } from '../types'

const router = useRouter()
const loading = ref(true)
const error = ref('')
const healthData = ref<HealthData | null>(null)
const info = ref<SystemInfo | null>(null)
const stats = ref<StatsData | null>(null)

async function load() {
  loading.value = true
  error.value = ''
  try {
    const [healthResult, systemResult, statsResult] = await Promise.all([
      health(),
      systemInfo(),
      featureStats(),
    ])
    healthData.value = healthResult
    info.value = systemResult
    stats.value = statsResult
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    loading.value = false
  }
}

function go(path: string) {
  router.push(path)
}

onMounted(load)
</script>

<template>
  <div class="page">
    <h1 class="page-title">ArcFace-Reproduction</h1>
    <p class="page-subtitle">本地 Web 人脸识别系统 · 真实模型推理 · CPU 可用</p>

    <el-alert
      v-if="error"
      :title="error"
      type="error"
      show-icon
      :closable="false"
      class="section-card"
    />

    <div v-loading="loading">
      <el-row :gutter="16">
        <el-col :span="6">
          <el-card shadow="never" class="section-card">
            <div class="muted">服务状态</div>
            <div class="status-line" style="margin: 8px 0">
              <el-tag :type="healthData?.status === 'ok' ? 'success' : 'danger'">
                {{ healthData?.status === 'ok' ? '运行中' : '未就绪' }}
              </el-tag>
            </div>
            <div class="muted">模式：{{ info?.mode ?? '-' }}</div>
          </el-card>
        </el-col>
        <el-col :span="6">
          <el-card shadow="never" class="section-card">
            <div class="muted">模型状态</div>
            <div class="status-line" style="margin: 8px 0">
              <el-tag :type="info?.model_loaded ? 'success' : 'danger'">
                {{ info?.model_loaded ? '已加载' : '未加载' }}
              </el-tag>
            </div>
            <div class="muted">维度：{{ info?.embedding_dim ?? '-' }}</div>
          </el-card>
        </el-col>
        <el-col :span="6">
          <el-card shadow="never" class="section-card">
            <div class="muted">数据库</div>
            <div class="status-line" style="margin: 8px 0">
              <el-tag :type="info?.database_loaded ? 'success' : 'danger'">
                {{ info?.database_loaded ? '已连接' : '不可用' }}
              </el-tag>
            </div>
            <div class="muted">特征数：{{ stats?.feature_count ?? '-' }}</div>
          </el-card>
        </el-col>
        <el-col :span="6">
          <el-card shadow="never" class="section-card">
            <div class="muted">注册身份</div>
            <div class="metric">{{ stats?.identity_count ?? '-' }}</div>
            <div class="muted">设备：{{ info?.device ?? '-' }}</div>
          </el-card>
        </el-col>
      </el-row>

      <el-card shadow="never" class="section-card">
        <template #header>系统信息</template>
        <el-descriptions :column="2" border>
          <el-descriptions-item label="项目">{{ info?.project_name ?? '-' }}</el-descriptions-item>
          <el-descriptions-item label="版本">{{ info?.system_version ?? '-' }}</el-descriptions-item>
          <el-descriptions-item label="运行模式">{{ info?.mode ?? '-' }}</el-descriptions-item>
          <el-descriptions-item label="访问地址">{{ info?.access_url ?? '-' }}</el-descriptions-item>
          <el-descriptions-item label="Checkpoint 指纹">
            <span class="mono">{{ info?.checkpoint_sha256_prefix ?? '-' }}</span>
          </el-descriptions-item>
          <el-descriptions-item label="Extractor">{{ info?.extractor_version ?? '-' }}</el-descriptions-item>
          <el-descriptions-item label="最大上传">
            {{ info ? Math.round(info.max_upload_bytes / 1024 / 1024) + ' MiB' : '-' }}
          </el-descriptions-item>
          <el-descriptions-item label="特征归一化">{{ stats?.normalization ?? '-' }}</el-descriptions-item>
        </el-descriptions>
      </el-card>

      <el-card shadow="never">
        <template #header>常用功能</template>
        <div class="toolbar" style="margin-bottom: 0">
          <el-button type="primary" @click="go('/verify')">1:1 人脸验证</el-button>
          <el-button @click="go('/search')">1:N 身份搜索</el-button>
          <el-button @click="go('/settings')">设置 / 身份管理</el-button>
          <el-button text @click="load">刷新状态</el-button>
        </div>
      </el-card>
    </div>
  </div>
</template>
