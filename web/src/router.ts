import { createRouter, createWebHistory } from 'vue-router'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', name: 'home', component: () => import('./views/HomeView.vue') },
    { path: '/verify', name: 'verify', component: () => import('./views/VerifyView.vue') },
    { path: '/search', name: 'search', component: () => import('./views/SearchView.vue') },
    { path: '/settings', name: 'settings', component: () => import('./views/SettingsView.vue') },
    // Old pages are no longer user-facing. Keep redirects so old bookmarks
    // cannot reach a removed page or trigger any data operation.
    { path: '/detect', redirect: '/' },
    { path: '/identities', redirect: '/settings' },
    { path: '/demo', redirect: '/' },
  ],
})

export default router
