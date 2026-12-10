<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { createIdentity, errorMessage, listIdentities, registerFace } from '../api'
import type { IdentityInfo } from '../types'
import ImagePicker from '../components/ImagePicker.vue'

const identities = ref<IdentityInfo[]>([])
const loading = ref(false)
const error = ref('')
const newName = ref('')
const selectedId = ref('')
const registerFile = ref<File | null>(null)
const registering = ref(false)
const pickerKey = ref(0)

async function load() {
  loading.value = true
  error.value = ''
  try {
    const data = await listIdentities()
    identities.value = data.identities
    if (selectedId.value && !identities.value.some((item) => item.identity_id === selectedId.value)) {
      selectedId.value = ''
    }
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    loading.value = false
  }
}

async function create() {
  const name = newName.value.trim()
  if (!name) {
    ElMessage.warning('请输入身份名称')
    return
  }
  try {
    const created = await createIdentity(name)
    ElMessage.success(`已创建身份：${created.identity_id}`)
    newName.value = ''
    selectedId.value = created.identity_id
    await load()
  } catch (exc) {
    error.value = errorMessage(exc)
  }
}

function onCurrent(row: IdentityInfo | null) {
  selectedId.value = row?.identity_id ?? ''
}

function setRegisterFile(file: File | null) {
  registerFile.value = file
}

async function register() {
  if (!selectedId.value) {
    ElMessage.warning('请先在表格中选择身份')
    return
  }
  if (!registerFile.value) {
    ElMessage.warning('请选择要注册的图片')
    return
  }
  registering.value = true
  error.value = ''
  try {
    const result = await registerFace(selectedId.value, registerFile.value)
    ElMessage.success(
      `已登记样本：${result.feature_id}，维度 ${result.embedding_dim}，norm=${result.embedding_norm.toFixed(4)}`,
    )
    registerFile.value = null
    pickerKey.value += 1
    await load()
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    registering.value = false
  }
}

onMounted(load)
</script>

<template>
  <div class="page">
    <h1 class="page-title">身份管理</h1>
    <p class="page-subtitle">查看身份与样本数；创建身份并为已选身份注册人脸图片。</p>

    <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" class="section-card" />
    <el-alert
      type="info"
      :closable="false"
      show-icon
      title="C5 不提供删除入口；注册会写入 SQLite 特征库，请确认图片归属与授权。"
      class="section-card"
    />

    <el-row :gutter="18">
      <el-col :span="14">
        <el-card shadow="never" class="section-card">
          <template #header>
            <div class="toolbar" style="margin: 0">
              <span>身份列表</span>
              <div class="grow"></div>
              <el-button size="small" :loading="loading" @click="load">刷新</el-button>
            </div>
          </template>
          <el-table
            v-loading="loading"
            :data="identities"
            highlight-current-row
            border
            @current-change="onCurrent"
          >
            <el-table-column prop="name" label="姓名" />
            <el-table-column prop="identity_id" label="身份 ID" />
            <el-table-column prop="sample_count" label="样本数" width="100" />
          </el-table>
          <div v-if="!loading && identities.length === 0" class="empty-hint" style="margin-top: 12px">
            尚未注册身份。请先创建身份，再注册人脸图片。
          </div>
        </el-card>
      </el-col>

      <el-col :span="10">
        <el-card shadow="never" class="section-card">
          <template #header>新建身份</template>
          <div class="toolbar" style="margin: 0">
            <el-input v-model="newName" placeholder="身份名称" maxlength="128" />
            <el-button type="primary" @click="create">创建</el-button>
          </div>
        </el-card>

        <el-card shadow="never" class="section-card">
          <template #header>注册人脸样本</template>
          <div class="muted" style="margin-bottom: 8px">
            当前选中：{{ selectedId || '未选择（请在左侧表格点击一行）' }}
          </div>
          <ImagePicker :key="pickerKey" label="选择注册图片" @change="setRegisterFile" />
          <el-button
            type="primary"
            class="full-width"
            style="margin-top: 12px"
            :loading="registering"
            :disabled="!selectedId || !registerFile"
            @click="register"
          >
            注册到选中身份
          </el-button>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>
