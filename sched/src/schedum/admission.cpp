#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>

#include "xsched/sched/schedum/admission.h"

using namespace xsched::sched;

namespace
{

int64_t ForegroundIdleMs()
{
    const char *env = std::getenv("XSCHED_SCHEDUM_FOREGROUND_IDLE_MS");
    if (env == nullptr || env[0] == '\0') return 0;
    char *end = nullptr;
    long value = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || value <= 0) return 0;
    return value;
}

} // namespace

void SchedUMAdmission::RecvHint(std::shared_ptr<const Hint> hint)
{
    if (hint->Type() != kHintTypePriority) return;
    auto priority_hint = std::dynamic_pointer_cast<const PriorityHint>(hint);
    if (priority_hint == nullptr) return;
    priorities_[priority_hint->Handle()] = std::clamp(
        priority_hint->Prio(), PRIORITY_MIN, PRIORITY_MAX);
}

void SchedUMAdmission::Apply(const Status &status, OperateFunc suspend,
                             AddTimerFunc add_timer)
{
    const int64_t idle_ms = ForegroundIdleMs();
    if (idle_ms <= 0) {
        foreground_idle_since_.clear();
        return;
    }

    const auto now = std::chrono::system_clock::now();
    std::map<XDevice, bool> foreground_ready;
    for (const auto &entry : status.xqueue_status) {
        const XQueueStatus &queue = *entry.second;
        if (queue.ready && GetPriority(queue.handle) > PRIORITY_DEFAULT) {
            foreground_ready[queue.device] = true;
        }
    }

    std::map<XDevice, bool> background_resume_allowed;
    for (const auto &entry : status.xqueue_status) {
        const XDevice &device = entry.second->device;
        if (foreground_ready[device]) {
            foreground_idle_since_.erase(device);
            background_resume_allowed[device] = false;
            continue;
        }

        auto [it, inserted] = foreground_idle_since_.emplace(device, now);
        auto deadline = it->second + std::chrono::milliseconds(idle_ms);
        bool allowed = now >= deadline;
        background_resume_allowed[device] = allowed;
        if (inserted && !allowed) add_timer(deadline);
    }

    // This is a SchedUM recovery admission decision layered after the policy.
    // It can delay a low-priority resume, but never changes which queue the
    // selected policy considers higher priority.
    for (const auto &entry : status.xqueue_status) {
        const XQueueStatus &queue = *entry.second;
        if (HasPriority(queue.handle) &&
            GetPriority(queue.handle) <= PRIORITY_DEFAULT &&
            !background_resume_allowed[queue.device]) {
            suspend(queue.handle);
        }
    }
}

void SchedUMAdmission::RemoveQueue(XQueueHandle queue)
{
    priorities_.erase(queue);
}

Priority SchedUMAdmission::GetPriority(XQueueHandle queue) const
{
    auto it = priorities_.find(queue);
    return it == priorities_.end() ? PRIORITY_DEFAULT : it->second;
}

bool SchedUMAdmission::HasPriority(XQueueHandle queue) const
{
    return priorities_.find(queue) != priorities_.end();
}
