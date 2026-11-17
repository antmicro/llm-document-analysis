<script>
    import { AesirCommandMenu } from '$aesir/src';

    let {
        open = $bindable(false),
        devices = [],
        placeholder = 'Search devices…',
        label = 'Add device to context',
        emptyText = 'No matching devices.',
        onSelection = null
    } = $props();

    const groups = $derived([
        {
            label: 'Devices',
            items: devices.map((device) => ({
                id: device.id,
                label: device.name ?? String(device.id),
                image: device.image
            }))
        }
    ]);

    function handleSelect(item) {
        const device = devices.find((entry) => entry.id === item.id) ?? item;
        onSelection?.(device);
        open = false;
    }
</script>

<AesirCommandMenu
    bind:open
    {groups}
    {placeholder}
    {label}
    {emptyText}
    title={label}
    shortcut={false}
    onselect={handleSelect}
/>
