<script setup lang="ts">
import { useRoute } from 'vue-router'

const route = useRoute()
const items = [
  { path: '/', label: '首页' },
  { path: '/verify', label: '1:1 人脸验证' },
  { path: '/search', label: '1:N 身份搜索' },
  { path: '/settings', label: '设置' },
]
</script>

<template>
  <el-container class="app-shell">
    <el-header class="app-header">
      <div class="brand">
        <span class="brand-mark">ArcFace</span>
        <span class="brand-sub">Reproduction · Local Web</span>
      </div>
      <el-menu
        :default-active="route.path"
        :ellipsis="false"
        mode="horizontal"
        router
        class="nav"
      >
        <el-menu-item v-for="item in items" :key="item.path" :index="item.path">
          {{ item.label }}
        </el-menu-item>
      </el-menu>
    </el-header>
    <el-main class="app-main">
      <router-view />
    </el-main>
    <el-footer class="app-footer">
      本地 Web 演示 · CPU 推理 · 不上传图片 · 仅用于授权数据
    </el-footer>
  </el-container>
</template>
