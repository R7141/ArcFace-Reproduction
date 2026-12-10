<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  analyzeImage,
  demoManifest,
  errorMessage,
  fetchAsFile,
  fetchAsObjectUrl,
  registerFace,
  searchImage,
  verifyImages,
} from '../api'
import type {
  AnalyzeData,
  DemoImage,
  DemoManifest,
  SearchData,
  VerifyData,
} from '../types'

const manifest = ref<DemoManifest | null>(null)
const loading = ref(false)
const error = ref('')
const actionLoading = ref(false)
const actionError = ref('')
const thresholdText = ref('')
const topK = ref(5)
const selectedA = ref<DemoImage | null>(null)
const selectedB = ref<DemoImage | null>(null)
const analysis = ref<AnalyzeData | null>(null)
const searchResult = ref<SearchData | null>(null)
const verifyResult = ref<VerifyData | null>(null)
const imageUrls = ref<Record<string, string>>({})

const groups = computed(() => {
  if (!manifest.value) return []
  const result = [...manifest.value.identities]
  if (manifest.value.unknown) result.push(manifest.value.unknown)
  return result
})

function parseThreshold(): number | null {
  const text = thresholdText.value.trim()
  if (!text) {
    actionError.value = '请输入阈值（必填）'
    return null
  }
  const value = Number(text)
  if (!Number.isFinite(value) || value < -1 || value > 1) {
    actionError.value = '阈值必须是 [-1, 1] 内的有限数值'
    return null
  }
  return value
}

async function load() {
  loading.value = true
  error.value = ''
  try {
    const data = await demoManifest()
    manifest.value = data
    await loadImages(data)
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    loading.value = false
  }
}

function revokeImages() {
  for (const url of Object.values(imageUrls.value)) {
    URL.revokeObjectURL(url)
  }
  imageUrls.value = {}
}

async function loadImages(manifestData: DemoManifest) {
  revokeImages()
  const groups = [
    ...manifestData.identities,
    ...(manifestData.unknown ? [manifestData.unknown] : []),
  ]
  const images = groups.flatMap((group) => group.images)
  await Promise.all(
    images.map(async (image) => {
      try {
        imageUrls.value[image.url] = await fetchAsObjectUrl(image.url)
      } catch {
        // Missing or unauthorized image: keep the placeholder state.
      }
    }),
  )
}

onBeforeUnmount(revokeImages)

function selectA(image: DemoImage) {
  selectedA.value = image
}

function selectB(image: DemoImage) {
  selectedB.value = image
}

async function runDetect(image: DemoImage) {
  actionLoading.value = true
  actionError.value = ''
  analysis.value = null
  try {
    const file = await fetchAsFile(image.url, image.name)
    analysis.value = await analyzeImage(file)
  } catch (exc) {
    actionError.value = errorMessage(exc)
  } finally {
    actionLoading.value = false
  }
}

async function runSearch(image: DemoImage) {
  const threshold = parseThreshold()
  if (threshold === null) return
  actionLoading.value = true
  actionError.value = ''
  searchResult.value = null
  try {
    const file = await fetchAsFile(image.url, image.name)
    searchResult.value = await searchImage(file, topK.value, threshold, true)
  } catch (exc) {
    actionError.value = errorMessage(exc)
  } finally {
    actionLoading.value = false
  }
}

async function runVerify() {
  if (!selectedA.value || !selectedB.value) {
    ElMessage.warning('请先选择图片 A 和 B')
    return
  }
  const threshold = parseThreshold()
  if (threshold === null) return
  actionLoading.value = true
  actionError.value = ''
  verifyResult.value = null
  try {
    const [fileA, fileB] = await Promise.all([
      fetchAsFile(selectedA.value.url, selectedA.value.name),
      fetchAsFile(selectedB.value.url, selectedB.value.name),
    ])
    verifyResult.value = await verifyImages(fileA, fileB, threshold)
  } catch (exc) {
    actionError.value = errorMessage(exc)
  } finally {
    actionLoading.value = false
  }
}

async function registerImage(image: DemoImage) {
  try {
    const result = await ElMessageBox.prompt(
      '请输入要注册到的 identity_id（需先在“身份管理”中创建）。确认图片已获授权。',
      '注册演示图片',
      { inputPlaceholder: 'identity_id', confirmButtonText: '确认注册', cancelButtonText: '取消' },
    )
    const identityId = result.value.trim()
    if (!identityId) {
      ElMessage.warning('identity_id 不能为空')
      return
    }
    actionLoading.value = true
    actionError.value = ''
    const file = await fetchAsFile(image.url, image.name)
    const registered = await registerFace(identityId, file)
    ElMessage.success(`已注册特征：${registered.feature_id}`)
  } catch (exc) {
    if (exc === 'cancel' || exc === 'close') return
    actionError.value = errorMessage(exc)
  } finally {
    actionLoading.value = false
  }
}

onMounted(load)
</script>

<template>
  <div class="page">
    <h1 class="page-title">演示数据</h1>
    <p class="page-subtitle">
      按身份分组展示本地演示图片；图片默认不提交 Git，请按 README 放入授权照片。
    </p>

    <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" class="section-card" />
    <el-alert
      type="info"
      :closable="false"
      show-icon
      title="演示图片仅用于本地展示；未知身份不会自动注册。注册操作需要手动输入 identity_id 并确认。"
      class="section-card"
    />

    <div v-loading="loading">
      <div v-if="!manifest && !error" class="empty-hint">尚未加载演示清单</div>
      <el-card v-for="group in groups" :key="group.id" shadow="never" class="section-card">
        <template #header>
          <div class="status-line">
            <span>{{ group.name }}</span>
            <el-tag size="small">{{ group.id }}</el-tag>
            <el-tag v-if="manifest?.unknown && group.id === manifest.unknown.id" size="small" type="warning">
              未知身份
            </el-tag>
          </div>
        </template>
        <div class="demo-grid">
          <div
            v-for="image in group.images"
            :key="image.url"
            class="demo-card"
            :class="{
              'selected-a': selectedA?.url === image.url,
              'selected-b': selectedB?.url === image.url,
            }"
          >
            <el-image v-if="imageUrls[image.url]" :src="imageUrls[image.url]" fit="cover">
              <template #error>
                <div class="empty-hint" style="border: none; height: 170px; display: flex; align-items: center; justify-content: center">
                  图片无法显示
                </div>
              </template>
            </el-image>
            <div
              v-else
              class="empty-hint"
              style="border: none; height: 170px; display: flex; align-items: center; justify-content: center"
            >
              图片未放置
            </div>
            <div class="demo-body">
              <div class="mono">{{ image.name }}</div>
              <div class="demo-actions">
                <el-button size="small" :loading="actionLoading" @click="runDetect(image)">检测</el-button>
                <el-button size="small" :loading="actionLoading" @click="runSearch(image)">搜索</el-button>
                <el-button size="small" @click="selectA(image)">设为 A</el-button>
                <el-button size="small" @click="selectB(image)">设为 B</el-button>
                <el-button size="small" type="primary" plain @click="registerImage(image)">注册</el-button>
              </div>
            </div>
          </div>
        </div>
      </el-card>

      <el-card shadow="never" class="section-card">
        <template #header>阈值与验证</template>
        <div class="toolbar">
          <span>阈值</span>
          <el-input v-model="thresholdText" placeholder="例如 0.42" style="width: 140px" />
          <span>Top-K</span>
          <el-input-number v-model="topK" :min="1" :max="100" />
          <el-button
            type="primary"
            :loading="actionLoading"
            :disabled="!selectedA || !selectedB || !thresholdText"
            @click="runVerify"
          >
            验证 A / B
          </el-button>
          <span class="muted">
            A：{{ selectedA?.name ?? '未选择' }}；B：{{ selectedB?.name ?? '未选择' }}
          </span>
        </div>
      </el-card>

      <el-alert v-if="actionError" :title="actionError" type="error" show-icon :closable="false" class="section-card" />

      <el-card v-if="analysis" shadow="never" class="section-card">
        <template #header>检测结果</template>
        <div class="toolbar">
          <img
            class="result-img"
            :src="`data:${analysis.aligned_image_mime};base64,${analysis.aligned_image_base64}`"
            alt="对齐图"
          />
          <div>
            <div>det_score：{{ analysis.det_score.toFixed(4) }}</div>
            <div>embedding_dim：{{ analysis.embedding_dim }}</div>
            <div class="muted">checkpoint：{{ analysis.checkpoint_sha256_prefix }}</div>
          </div>
        </div>
      </el-card>

      <el-card v-if="searchResult" shadow="never" class="section-card">
        <template #header>搜索结果</template>
        <div class="toolbar">
          <el-tag :type="searchResult.status === 'matched' ? 'success' : searchResult.status === 'unknown' ? 'warning' : 'info'">
            {{ searchResult.status }}
          </el-tag>
          <span>兼容特征：{{ searchResult.compatible_features }} / {{ searchResult.total_features }}</span>
          <span>耗时：{{ searchResult.elapsed_ms.toFixed(1) }} ms</span>
        </div>
        <el-table :data="searchResult.matches" border size="small">
          <el-table-column type="index" label="排名" width="70" />
          <el-table-column prop="identity_name" label="姓名" />
          <el-table-column prop="identity_id" label="身份 ID" />
          <el-table-column label="相似度">
            <template #default="{ row }">{{ row.score.toFixed(6) }}</template>
          </el-table-column>
          <el-table-column prop="sample_count" label="样本数" width="100" />
        </el-table>
      </el-card>

      <el-card v-if="verifyResult" shadow="never" class="section-card">
        <template #header>验证结果</template>
        <div class="toolbar">
          <el-tag :type="verifyResult.is_match ? 'success' : 'danger'" size="large">
            {{ verifyResult.is_match ? '匹配' : '不匹配' }}
          </el-tag>
          <span>similarity：{{ verifyResult.similarity.toFixed(6) }}</span>
          <span>threshold：{{ verifyResult.threshold.toFixed(6) }}</span>
        </div>
        <div class="muted">相似度不是概率，也不等于真实部署认证结论。</div>
      </el-card>
    </div>
  </div>
</template>
