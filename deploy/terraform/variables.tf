variable "kubeconfig" {
  description = "Path to the kubeconfig file."
  type        = string
  default     = "~/.kube/config"
}

variable "kube_context" {
  description = "kubeconfig context of the kind cluster."
  type        = string
  default     = "kind-infer-kit"
}

variable "image" {
  description = "Image of the plain Deployment, loaded into kind."
  type        = string
  default     = "infer-kit:dev"
}

variable "ray_image" {
  description = "Image of the Ray cluster, loaded into kind."
  type        = string
  default     = "infer-kit-ray:dev"
}

variable "ray_enabled" {
  description = "Deploy KubeRay and the RayService (about 2.3 GiB of memory)."
  type        = bool
  default     = true
}
