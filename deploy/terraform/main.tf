locals {
  root = "${path.module}/../.."

  # The YAML in deploy/ is the source; Terraform only swaps the image tags
  namespace = yamldecode(file("${local.root}/deploy/k8s/namespace.yaml"))
  app = [
    for name in ["deployment", "service", "hpa"] :
    yamldecode(replace(
      file("${local.root}/deploy/k8s/${name}.yaml"),
      "image: infer-kit:dev",
      "image: ${var.image}",
    ))
  ]
  rayservice = yamldecode(replace(
    file("${local.root}/deploy/ray/rayservice.yaml"),
    "image: infer-kit-ray:dev",
    "image: ${var.ray_image}",
  ))
  service_monitor = yamldecode(file("${local.root}/deploy/monitoring/servicemonitor.yaml"))
}

# kind has no metrics API; the HPA needs metrics-server
resource "helm_release" "metrics_server" {
  name       = "metrics-server"
  repository = "https://kubernetes-sigs.github.io/metrics-server/"
  chart      = "metrics-server"
  version    = "3.14.0"
  namespace  = "kube-system"
  wait       = true

  set_list = [{ name = "args", value = ["--kubelet-insecure-tls"] }]
}

# Prometheus, Grafana (localhost:3000, admin / infer-kit) and node exporter
resource "helm_release" "monitoring" {
  name             = "monitoring"
  repository       = "https://prometheus-community.github.io/helm-charts"
  chart            = "kube-prometheus-stack"
  version          = "94.2.2"
  namespace        = "monitoring"
  create_namespace = true
  wait             = true
  timeout          = 600

  values = [file("${local.root}/deploy/monitoring/values.yaml")]
}

# KubeRay operator; it owns the RayService CRD
resource "helm_release" "kuberay" {
  count = var.ray_enabled ? 1 : 0

  name             = "kuberay-operator"
  repository       = "https://ray-project.github.io/kuberay-helm/"
  chart            = "kuberay-operator"
  version          = "1.8.0"
  namespace        = "kuberay"
  create_namespace = true
  wait             = true
}

resource "kubernetes_manifest" "namespace" {
  manifest = local.namespace
}

# The Grafana sidecar loads ConfigMaps with this label
resource "kubernetes_config_map_v1" "dashboard" {
  metadata {
    name      = "infer-kit-dashboard"
    namespace = helm_release.monitoring.namespace
    labels    = { grafana_dashboard = "1" }
  }

  data = {
    "infer-kit.json" = file("${local.root}/deploy/monitoring/dashboards/infer-kit.json")
  }
}

# Helm waits for the Deployment rollout; the raw chart also takes the ServiceMonitor CRD object
resource "helm_release" "app" {
  name      = "infer-kit"
  chart     = "${path.module}/charts/manifests"
  namespace = local.namespace.metadata.name
  wait      = true
  timeout   = 300

  values = [yamlencode({
    manifests = concat(local.app, [local.service_monitor])
  })]

  depends_on = [kubernetes_manifest.namespace, helm_release.metrics_server, helm_release.monitoring]
}

# Helm does not wait for a RayService; make up waits with kubectl
resource "helm_release" "rayservice" {
  count = var.ray_enabled ? 1 : 0

  name      = "infer-kit-ray"
  chart     = "${path.module}/charts/manifests"
  namespace = local.namespace.metadata.name

  values = [yamlencode({ manifests = [local.rayservice] })]

  depends_on = [helm_release.kuberay, kubernetes_manifest.namespace]
}
