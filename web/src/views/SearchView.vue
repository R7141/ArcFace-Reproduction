<script setup lang="ts">
import { computed, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { errorMessage, searchCandidates } from '../api'
import type { CandidateSearchData } from '../types'
import ImagePicker from '../components/ImagePicker.vue'

const file = ref<File | null>(null)
const loading = ref(false)
const error = ref('')
const result = ref<CandidateSearchData | null>(null)

const canSearch = computed(() => Boolean(file.value && !loading.value))

function setFile(selected: File | null) {
  file.value = selected
  if (!selected) result.value = null
}

async function search() {
  if (!file.value || loading.value) {
    if (!file.value) ElMessage.warning('请选择查询图片')
    return
  }
  loading.value = true
  error.value = ''
  result.value = null
  try {
    result.value = await searchCandidates(file.value)
  } catch (exc) {
    error.value = errorMessage(exc)
  } finally {
    loading.value = false
  }
}
</script>

<template>
  <div class="page">
    <h1 class="page-title">1:N 身份搜索</h1>
    <p class="page-subtitle">
      上传一张人脸图片，系统自动检测、对齐、提取特征，并按相似度展示候选身份。
    </p>

    <el-card shadow="never" class="section-card search-query-card">
      <template #header>查询图片</template>
      <ImagePicker label="选择查询图片" @change="setFile" />
    </el-card>

    <div class="search-actions">
      <div class="muted">
        按相似度从高到低排序，最多展示相似度不低于 0.5 的前 20 个候选身份。
      </div>
      <el-button
        type="primary"
        :loading="loading"
        :disabled="!canSearch"
        @click="search"
      >
        执行搜索
      </el-button>
    </div>

    <el-card shadow="never" class="search-results">
      <template #header>搜索结果</template>
      <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" />
      <div v-if="!result && !error" class="empty-hint">尚未执行搜索</div>
      <div v-if="result">
        <div class="toolbar">
          <span>展示下限：{{ result.display_min_score.toFixed(1) }}</span>
          <span>最多展示：{{ result.max_candidates }} 个</span>
          <span>候选数：{{ result.matches.length }}</span>
          <span>兼容特征：{{ result.compatible_features }} / {{ result.total_features }}</span>
          <span>跳过：{{ result.skipped_incompatible }}</span>
          <span>耗时：{{ result.elapsed_ms.toFixed(1) }} ms</span>
        </div>
        <el-alert
          type="info"
          :closable="false"
          show-icon
          title="仅展示相似度不低于 0.5 的前 20 个候选身份。候选结果按相似度降序排列，排名第一不代表身份确认。"
        />
        <div v-if="result.matches.length === 0" class="empty-hint" style="margin-top: 14px">
          未找到相似度不低于 0.5 的候选身份。
        </div>
        <el-table v-else :data="result.matches" border style="margin-top: 14px">
          <el-table-column type="index" label="排名" width="70" />
          <el-table-column prop="identity_name" label="姓名" />
          <el-table-column prop="identity_id" label="身份 ID" />
          <el-table-column label="相似度">
            <template #default="{ row }">{{ row.score.toFixed(6) }}</template>
          </el-table-column>
          <el-table-column prop="sample_count" label="样本数" width="100" />
        </el-table>
      </div>
    </el-card>
  </div>
</template>
