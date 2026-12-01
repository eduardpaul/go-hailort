package hailort

/*
#include "shim.h"
*/
import "C"

import "fmt"

// Status is a HailoRT status code (hailo_status). It is an error; compare with errors.Is,
// which also sees through CallError.
type Status int //nolint:errname // mirrors hailo_status

// The statuses callers usually want to tell apart, taken from hailort.h. Any other code
// is still a Status.
const (
	StatusSuccess               = Status(C.HAILO_SUCCESS)
	StatusInvalidArgument       = Status(C.HAILO_INVALID_ARGUMENT)
	StatusOutOfHostMemory       = Status(C.HAILO_OUT_OF_HOST_MEMORY)
	StatusTimeout               = Status(C.HAILO_TIMEOUT)
	StatusInvalidOperation      = Status(C.HAILO_INVALID_OPERATION)
	StatusInternalFailure       = Status(C.HAILO_INTERNAL_FAILURE)
	StatusInvalidHEF            = Status(C.HAILO_INVALID_HEF)
	StatusDriverOperationFailed = Status(C.HAILO_DRIVER_OPERATION_FAILED)
	StatusNotFound              = Status(C.HAILO_NOT_FOUND)
	StatusStreamAbort           = Status(C.HAILO_STREAM_ABORT)
	StatusDriverNotInstalled    = Status(C.HAILO_DRIVER_NOT_INSTALLED)
	StatusOutOfFWMemory         = Status(C.HAILO_OUT_OF_FW_MEMORY)
	StatusNotSupported          = Status(C.HAILO_NOT_SUPPORTED)
	StatusOutOfPhysicalDevices  = Status(C.HAILO_OUT_OF_PHYSICAL_DEVICES)
)

// Error is HailoRT's name for the status and its number, e.g. "HAILO_TIMEOUT (4)".
func (s Status) Error() string {
	if m := C.ghrt_status_message(C.int(s)); m != nil {
		return fmt.Sprintf("%s (%d)", C.GoString(m), int(s))
	}
	return fmt.Sprintf("hailo_status %d", int(s))
}

// CallError is a failed HailoRT call: which step failed, and the status it returned.
// errors.Is(err, hailort.StatusTimeout) works through it.
type CallError struct {
	Op     string
	Status Status
}

// Error is "hailort: <op>: <status>".
func (e *CallError) Error() string { return "hailort: " + e.Op + ": " + e.Status.Error() }

// Unwrap returns the Status, for errors.Is.
func (e *CallError) Unwrap() error { return e.Status }

// callErr turns a shim return code into a *CallError, or nil for success.
func callErr(op string, rc C.int) error {
	if rc == 0 {
		return nil
	}
	return &CallError{Op: op, Status: Status(rc)}
}
