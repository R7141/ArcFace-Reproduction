<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { UploadFile } from 'element-plus'
import {
  analyzeImage,
  deleteIdentity,
  errorMessage,
  listIdentities,
  registerIdentityWithFaces,
} from '../api'
import type { AnalyzeData, IdentityInfo } from '../types'

interface PhotoItem {
  key: string
  file: File
  preview: string
  status: 'processing' | 'ready' | 'error'
  message: string
  analysis?: AnalyzeData
}

const identities = ref<IdentityInfo[]>([])
const loading = ref(false)
const error = ref('')
const name = ref('')
const photos = ref<PhotoItem[]>([])
const saving = ref(false)

const processing = computed(() => photos.value.some((item) => item.status === 'processing'))
const canConfirm = computed(
  () =>
    Boolean(name.value.trim()) &&
    photos.value.length > 0 &&
    !processing.value &&
    !saving.value &&
    photos.value.every((item) => item.status === 'ready'),
)

function fileKey(file: File): string {
  return `${file.name}:${file.size}:${file.lastModified}`
}

async function load() {
  loading.value = true
  error.value = ''
  try {
    identities.value = (await listIdentities()).identities
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    loading.value = false
  }
}

function onFileChange(uploadFile: UploadFile) {
  const file = uploadFile.raw
  if (!file) return
  if (!file.type.startsWith('image/')) {
    ElMessage.error('请选择 JPG / PNG / BMP / WebP 图片')
    return
  }
  const key = fileKey(file)
  if (photos.value.some((item) => item.key === key)) {
    ElMessage.warning('这张图片已经加入列表')
    return
  }
  const item = reactive<PhotoItem>({
    key,
    file,
    preview: URL.createObjectURL(file),
    status: 'processing',
    message: '正在检测人脸、对齐并提取特征…',
  })
  photos.value.push(item)
  void analyze(item)
}

async function analyze(item: PhotoItem) {
  try {
    const analysis = await analyzeImage(item.file)
    item.analysis = analysis
    item.status = 'ready'
    item.message = `检测通过 · 112×112 对齐 · 512 维 · norm ${analysis.embedding_norm.toFixed(4)}`
  } catch (exc) {
    item.status = 'error'
    item.message = errorMessage(exc)
  }
}

function removePhoto(index: number) {
  const item = photos.value[index]
  if (item) URL.revokeObjectURL(item.preview)
  photos.value.splice(index, 1)
}

function resetForm() {
  for (const item of photos.value) URL.revokeObjectURL(item.preview)
  photos.value = []
  name.value = ''
  error.value = ''
}

async function confirmRegister() {
  if (!canConfirm.value) {
    ElMessage.warning('请先填写身份名称，并确保每张图片都通过检测和对齐')
    return
  }
  saving.value = true
  error.value = ''
  try {
    const result = await registerIdentityWithFaces(
      name.value.trim(),
      photos.value.map((item) => item.file),
    )
    ElMessage.success(
      `身份已注册：${result.name}，${result.sample_count} 张人脸特征，维度 ${result.embedding_dims[0] ?? 512}`,
    )
    resetForm()
    await load()
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    saving.value = false
  }
}

async function removeIdentity(row: IdentityInfo) {
  try {
    await ElMessageBox.confirm(
      `删除身份“${row.name}”及其全部 ${row.sample_count} 个特征？此操作不可撤销。`,
      '确认删除身份',
      {
        type: 'warning',
        confirmButtonText: '删除',
        cancelButtonText: '取消',
      },
    )
  } catch {
    return
  }
  try {
    await deleteIdentity(row.identity_id)
    ElMessage.success(`已删除身份：${row.name}`)
    await load()
  } catch (exc) {
    error.value = errorMessage(exc)
  }
}

onMounted(load)
onBeforeUnmount(() => {
  for (const item of photos.value) URL.revokeObjectURL(item.preview)
})
</script>

<template>
  <div>
    <el-alert
      type="info"
      :closable="false"
      show-icon
      title="注册会先检测人脸、五点对齐并提取 512 维特征；只有你点击“确认注册”后才写入数据库。若任一照片失败，不会创建身份或部分特征。"
      class="section-card"
    />

    <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" class="section-card" />

    <el-card v-loading="loading" shadow="never" class="section-card">
      <template #header>
        <div class="toolbar" style="margin: 0">
          <span>已有身份</span>
          <div class="grow"></div>
          <el-button size="small" :loading="loading" @click="load">刷新</el-button>
        </div>
      </template>
      <el-table :data="identities" border>
        <el-table-column prop="name" label="姓名" />
        <el-table-column prop="identity_id" label="身份 ID" />
        <el-table-column prop="sample_count" label="样本数" width="100" />
        <el-table-column label="操作" width="100">
          <template #default="{ row }">
            <el-button type="danger" text size="small" @click="removeIdentity(row)">删除</el-button>
          </template>
        </el-table-column>
      </el-table>
      <div v-if="!loading && identities.length === 0" class="empty-hint" style="margin-top: 12px">
        尚未注册身份。
      </div>
    </el-card>

    <el-card shadow="never">
      <template #header>注册新身份</template>
      <div class="toolbar" style="margin: 0 0 14px">
        <el-input
          v-model="name"
          placeholder="身份名称（例如：Demo Person 006）"
          maxlength="128"
          style="max-width: 360px"
        />
        <el-button text @click="resetForm">清空</el-button>
      </div>

      <el-upload
        drag
        multiple
        :auto-upload="false"
        :show-file-list="false"
        accept="image/*"
        :on-change="onFileChange"
      >
        <div class="picker-inner">
          <span class="picker-icon">＋</span>
          <div>拖拽一张或多张人脸照片到此处，或点击选择</div>
          <small>每人可上传多张；每张必须只包含一张清晰人脸</small>
        </div>
      </el-upload>

      <div v-if="photos.length" class="photo-grid">
        <div v-for="(item, index) in photos" :key="item.key" class="photo-card">
          <img :src="item.preview" :alt="item.file.name" />
          <div class="photo-meta">
            <div class="photo-name">{{ item.file.name }}</div>
            <el-tag v-if="item.status === 'processing'" type="warning">处理中</el-tag>
            <el-tag v-else-if="item.status === 'ready'" type="success">可用</el-tag>
            <el-tag v-else type="danger">失败</el-tag>
            <el-button text type="danger" size="small" @click="removePhoto(index)">移除</el-button>
          </div>
          <div class="photo-message">{{ item.message }}</div>
        </div>
      </div>

      <div class="toolbar" style="margin: 14px 0 0">
        <el-button
          type="primary"
          :loading="saving"
          :disabled="!canConfirm"
          @click="confirmRegister"
        >
          确认注册
        </el-button>
        <span class="muted">检测成功不等于注册成功；确认后才写入数据库。</span>
      </div>
    </el-card>
  </div>
</template>
