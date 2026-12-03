output "api_url" {
  value = "http://localhost:8080"
}

output "ray_url" {
  value = var.ray_enabled ? "http://localhost:8081" : null
}

output "grafana_url" {
  value = "http://localhost:3000/d/infer-kit"
}
