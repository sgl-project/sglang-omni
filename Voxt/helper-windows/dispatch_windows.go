//go:build windows

package main

import (
	"fmt"
	"unsafe"

	"golang.org/x/sys/windows"
)

// The few IDispatch calls an Office-style automation server needs: read a property, call a method.
const (
	comQueryInterface         = 0
	dispatchGetIDsOfNames     = 5
	dispatchInvoke            = 6
	dispatchMethod            = 1
	dispatchPropertyGet       = 2
	dispatchPropertyPut       = 4
	dispatchIDPropertyPut     = -3
	variantEmpty              = 0
	variantInt16              = 2
	variantInt32              = 3
	variantBSTR               = 8
	variantDispatch           = 9
	variantBool               = 11
	variantInt8               = 16
	variantUint8              = 17
	variantUint16             = 18
	variantUint32             = 19
	variantInt64              = 20
	variantUint64             = 21
	variantInt                = 22
	variantUint               = 23
	localeUserDefault         = 0x0400
	automationNotRunningError = 0x800401e3
)

var (
	procCLSIDFromProgID = ole32.NewProc("CLSIDFromProgID")
	procGetActiveObject = oleaut32.NewProc("GetActiveObject")
	procSysAllocString  = oleaut32.NewProc("SysAllocString")
	procVariantClear    = oleaut32.NewProc("VariantClear")

	interfaceNull     = windows.GUID{}
	interfaceDispatch = windows.GUID{Data1: 0x00020400, Data4: [8]byte{0xc0, 0, 0, 0, 0, 0, 0, 0x46}}
)

// variant is a VARIANT as 64-bit Windows lays it out: 24 bytes.
type variant struct {
	kind     uint16
	reserved [3]uint16
	data     unsafe.Pointer // the union's first word: a pointer, or a number in its low bytes
	extra    uintptr
}

// bits is the union's first word as a number.
func (value *variant) bits() uint64 {
	return *(*uint64)(unsafe.Pointer(&value.data))
}

type dispatchParameters struct {
	arguments      *variant
	namedArguments *int32
	count          uint32
	namedCount     uint32
}

func (value *variant) clear() {
	procVariantClear.Call(uintptr(unsafe.Pointer(value)))
}

func int32Variant(number int32) variant {
	value := variant{kind: variantInt32}
	*(*uint64)(unsafe.Pointer(&value.data)) = uint64(uint32(number))
	return value
}

// runningObject returns the automation server that progID names, only when it is already running.
func runningObject(progID string) (*comObject, error) {
	name, err := windows.UTF16PtrFromString(progID)
	if err != nil {
		return nil, err
	}
	var class windows.GUID
	if result, _, _ := procCLSIDFromProgID.Call(uintptr(unsafe.Pointer(name)), uintptr(unsafe.Pointer(&class))); int32(result) < 0 {
		return nil, hresultError("CLSIDFromProgID("+progID+")", result)
	}
	var unknown *comObject
	if result, _, _ := procGetActiveObject.Call(uintptr(unsafe.Pointer(&class)), 0, uintptr(unsafe.Pointer(&unknown))); int32(result) < 0 || unknown == nil {
		return nil, hresultError("GetActiveObject("+progID+")", result)
	}
	defer unknown.release()
	return unknown.output(comQueryInterface, uintptr(unsafe.Pointer(&interfaceDispatch)))
}

func (object *comObject) dispatchID(name string) (int32, error) {
	text, err := windows.UTF16PtrFromString(name)
	if err != nil {
		return 0, err
	}
	var id int32
	result := object.call(dispatchGetIDsOfNames,
		uintptr(unsafe.Pointer(&interfaceNull)),
		uintptr(unsafe.Pointer(&text)),
		1,
		localeUserDefault,
		uintptr(unsafe.Pointer(&id)),
	)
	if int32(result) < 0 {
		return 0, hresultError("GetIDsOfNames("+name+")", result)
	}
	return id, nil
}

// invoke calls name with arguments in their natural order; the caller clears the result.
func (object *comObject) invoke(name string, flags uint16, arguments ...variant) (variant, error) {
	var output variant
	id, err := object.dispatchID(name)
	if err != nil {
		return output, err
	}
	// IDispatch takes its arguments last first.
	reversed := make([]variant, len(arguments))
	for index, argument := range arguments {
		reversed[len(arguments)-1-index] = argument
	}
	parameters := dispatchParameters{count: uint32(len(reversed))}
	if len(reversed) > 0 {
		parameters.arguments = &reversed[0]
	}
	named := int32(dispatchIDPropertyPut)
	if flags == dispatchPropertyPut {
		parameters.namedArguments = &named
		parameters.namedCount = 1
	}
	result := object.call(dispatchInvoke,
		uintptr(id),
		uintptr(unsafe.Pointer(&interfaceNull)),
		localeUserDefault,
		uintptr(flags),
		uintptr(unsafe.Pointer(&parameters)),
		uintptr(unsafe.Pointer(&output)),
		0,
		0,
	)
	if int32(result) < 0 {
		return variant{}, hresultError("Invoke("+name+")", result)
	}
	return output, nil
}

// child reads a property that holds another automation object.
func (object *comObject) child(name string) (*comObject, error) {
	value, err := object.invoke(name, dispatchPropertyGet)
	if err != nil {
		return nil, err
	}
	if value.kind != variantDispatch || value.data == nil {
		value.clear()
		return nil, fmt.Errorf("%s is not an object (VARIANT type %d)", name, value.kind)
	}
	// The VARIANT's reference becomes the caller's; it is not cleared.
	return (*comObject)(value.data), nil
}

func (object *comObject) stringProperty(name string) (string, error) {
	value, err := object.invoke(name, dispatchPropertyGet)
	if err != nil {
		return "", err
	}
	if value.kind != variantBSTR {
		value.clear()
		return "", fmt.Errorf("%s is not a string (VARIANT type %d)", name, value.kind)
	}
	// readBSTR frees the string, which is all VariantClear would do.
	return readBSTR((*uint16)(value.data)), nil
}

func (object *comObject) integerProperty(name string) (int64, error) {
	value, err := object.invoke(name, dispatchPropertyGet)
	if err != nil {
		return 0, err
	}
	defer value.clear()
	return variantInteger(value)
}

func variantInteger(value variant) (int64, error) {
	bits := value.bits()
	switch value.kind {
	case variantInt8:
		return int64(int8(bits)), nil
	case variantInt16:
		return int64(int16(bits)), nil
	case variantInt32, variantInt:
		return int64(int32(bits)), nil
	case variantInt64:
		return int64(bits), nil
	case variantUint8:
		return int64(uint8(bits)), nil
	case variantUint16:
		return int64(uint16(bits)), nil
	case variantUint32, variantUint:
		return int64(uint32(bits)), nil
	case variantUint64:
		return int64(uint64(bits)), nil
	case variantBool:
		if int16(bits) != 0 {
			return 1, nil
		}
		return 0, nil
	}
	return 0, fmt.Errorf("VARIANT type %d is not a number", value.kind)
}

func (object *comObject) setIntegerProperty(name string, number int32) error {
	value, err := object.invoke(name, dispatchPropertyPut, int32Variant(number))
	value.clear()
	return err
}
